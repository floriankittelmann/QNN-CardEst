import abc
import json
import os
from typing import Tuple, Any
import pandas as pd
import sqlglot
from tqdm import tqdm
from pkg_root_path import get_root_path


def get_table_alias_mapping(query: str):
    parsed_sql = sqlglot.parse_one(query)
    return {table.alias_or_name: table.name for table in parsed_sql.find_all(sqlglot.exp.Table)}


def is_a_join_condition(_condition: Tuple[str, str, str]) -> bool:
    return "." in _condition[2]


def get_all_conditions_and_joins(query: str) -> Tuple[list[Tuple[str, str, str]], list[Tuple[str, str, str]]]:
    parsed_sql = sqlglot.parse_one(query)
    where_statement_parsed = parsed_sql.find(sqlglot.exp.Where)
    where_statement = str(where_statement_parsed).replace("WHERE", "").strip()
    condition_split = where_statement.split(" AND ")
    list_conditions: list[tuple] = []
    list_join_condition: list[tuple] = []
    for condition in condition_split:
        splitted = condition.split(" ")
        table_attr = splitted[0]
        operator = splitted[1]
        value = ' '.join([splitted[i] for i in range(2, len(splitted))])
        condition_tuple = (table_attr, operator, value)
        if is_a_join_condition(condition_tuple):
            list_join_condition.append(condition_tuple)
        else:
            list_conditions.append(condition_tuple)
    return list_conditions, list_join_condition


class StatsBaseDatasetGen:
    TABLE_NAMES: list[str] = [
        "badges",
        "comments",
        "postHistory",
        "postLinks",
        "posts",
        "tags",
        "users",
        "votes"
    ]

    def __init__(self, dump_filename: str):
        print('Start reading database tables')
        self.raw_table_data: dict[str, pd.DataFrame] = {name: self.__read_csv(name) for name in self.TABLE_NAMES}
        print('✅')

        print("Start reading STATS-CEB Queries")
        self.__main_queries_sqls: list[str]
        self.__main_queries_cards: list[float]
        self.__main_queries_sqls, self.__main_queries_cards = self.__read_main_queries()
        print('✅')

        print("Start reading STATS-CEB Sub-Queries")
        self.__sub_queries_sqls: list[str] = []
        self.__sub_queries_cards: list[float] = []
        self.__sub_queries_sqls, self.__sub_queries_cards = self.__read_sub_queries()
        print('✅')

        print('Start creating meta data')
        self.__meta_data: dict = self._generate_meta_data()
        print('✅')

        print('Start creating dataset')
        self.__json_dataset: dict = self.__create_dataset()
        print('✅')

        print("Dump Json File")
        dump_path: str = self.__dump_dataset(dump_filename)
        print("Successfully written file ✅")
        print("Please see file in: {}".format(dump_path))

    @abc.abstractmethod
    def _generate_meta_data(self) -> dict:
        pass

    @abc.abstractmethod
    def _get_data_entry_for_one_sql_sample(self, sql: str, initial_card: float) -> Tuple[dict, str]:
        pass

    def __create_dataset(self) -> dict:
        dict_dataset: dict[str, dict[str, Any]] = {}
        print("Start creating the dataset from main queries")
        progress_bar = tqdm(range(len(self.__main_queries_sqls)))
        nof_duplicates = 0
        for i, sql in enumerate(self.__main_queries_sqls):
            if sql not in dict_dataset.keys():
                data_entry, sql = self._get_data_entry_for_one_sql_sample(sql, self.__main_queries_cards[i])
                dict_dataset[sql] = data_entry
            else:
                nof_duplicates += 1
            progress_bar.update(1)
        progress_bar.close()
        print('✅')

        print("Start creating the dataset from sub queries")
        progress_bar = tqdm(range(len(self.__sub_queries_sqls)))
        for i, sql in enumerate(self.__sub_queries_sqls):
            if sql not in dict_dataset.keys():
                data_entry, sql = self._get_data_entry_for_one_sql_sample(sql, self.__sub_queries_cards[i])
                dict_dataset[sql] = data_entry
            else:
                nof_duplicates += 1
            progress_bar.update(1)
        progress_bar.close()
        print('✅')

        print("Nof Duplicates not attached: {}".format(nof_duplicates))
        return dict_dataset

    def __dump_dataset(self, name: str):
        dump = os.path.join("datasets/9_StatsDatasets", name)
        absolute_json_path = os.path.join(get_root_path(), dump)
        with open(absolute_json_path, 'w') as outfile:
            json_content = json.dumps({"metadata": self.__meta_data, "data": self.__json_dataset}, indent=4)
            outfile.write(json_content)
        return dump

    def __read_csv(self, table_name: str) -> pd.DataFrame:
        base_url_csv: str = os.path.join(get_root_path(), "datasets/stats-ceb")
        return pd.read_csv(os.path.join(base_url_csv, "{}.csv".format(table_name)))

    def __read_main_queries(self) -> Tuple[list[str], list[float]]:
        file_queries = open(os.path.join(get_root_path(), 'datasets/stats-ceb/stats_CEB.sql'), 'r')
        all_lines = file_queries.readlines()
        list_lines_splitted = [line.strip() for line in all_lines]
        list_queries = [str(line.split("||")[1]) for line in list_lines_splitted]
        list_cards = [float(line.split("||")[0]) for line in list_lines_splitted]
        return list_queries, list_cards

    def __read_sub_queries(self) -> Tuple[list[str], list[float]]:
        file_queries = open(os.path.join(get_root_path(), 'datasets/stats-ceb'
                                                          '/stats_CEB_sub_queries_results.txt'), 'r')
        all_lines = file_queries.readlines()
        list_lines_splitted = [line.strip() for line in all_lines]
        list_queries: list[str] = []
        list_cards: list[float] = []
        nof_skipped = 0
        for line in list_lines_splitted:
            sql = str(line.split("||")[0])
            card = str(line.split("||")[1])
            if card == "skipped":
                nof_skipped += 1
            else:
                list_queries.append(sql)
                list_cards.append(float(card))
        print("{} SQLs were skipped in the card calculation, because of too long processing time".format(nof_skipped))
        return list_queries, list_cards
