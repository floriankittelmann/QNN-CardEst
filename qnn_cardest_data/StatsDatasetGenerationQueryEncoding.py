from typing import Tuple
import numpy as np
import pandas as pd
from .StatsBaseDatasetGen import StatsBaseDatasetGen, get_table_alias_mapping, get_all_conditions_and_joins


def get_one_hot_from_list(element: str, list_of_elements: list[str]) -> list[float]:
    return get_one_hot_enc(list_of_elements.index(element), len(list_of_elements))


def get_one_hot_enc(index: int, nof_total: int) -> list[float]:
    if index >= nof_total or index < 0 or nof_total < 1:
        raise Exception("invalid input")
    return [1.0 if index == i else 0.0
            for i in range(nof_total)]

class StatsDatasetGenerationQueryEncoding(StatsBaseDatasetGen):

    OPERATORS = [
        "=",
        ">=",
        "<=",
        ">",
        "<"
    ]

    PRIMARY_FOREIGN_KEYS = [
        "p.Id",
        "pl.PostId",
        "pl.RelatedPostId",
        "t.ExcerptPostId",
        "c.PostId",
        "ph.PostId",
        "v.PostId",
        "u.Id",
        "c.UserId",
        "p.OwnerUserId",
        "p.EditorUserId",
        "ph.UserId",
        "v.UserId",
        "b.UserId"
    ]

    def __init__(self):
        self.columns = []
        self.min_max_values: dict[str, Tuple[float, float]] = {}
        super().__init__("query-encoding-without-samples.json")

    def _generate_meta_data(self) -> dict:
        for table_name in self.raw_table_data.keys():
            for column_name in self.raw_table_data[table_name].columns:
                column_caption = "{}.{}".format(table_name, column_name)
                self.columns.append(column_caption)
                pd_column = self.raw_table_data[table_name][column_name].copy()
                if pd_column.dtypes == "object":
                    pd_column = pd.to_datetime(pd_column).apply(lambda x: x.value)  # type: ignore
                self.min_max_values[column_caption] = (float(np.min(pd_column).item()), float(np.max(pd_column).item()))
        return {"min_max_values": self.min_max_values}

    def _get_data_entry_for_one_sql_sample(self, sql: str, initial_card: float) -> Tuple[dict, str]:
        dict_alias_to_tablename = get_table_alias_mapping(sql)
        predicates_conditions, join_conditions = get_all_conditions_and_joins(sql)

        list_table_idx: list[int] = [self.TABLE_NAMES.index(table_name)
                                     for table_name in dict_alias_to_tablename.values()]

        list_tables_enc: list[float] = [1.0 if i in list_table_idx else 0.0 for i in range(len(self.TABLE_NAMES))]

        list_joins_enc: list[list[float]] = []
        for join_con in join_conditions:
            column_idx_one = self.PRIMARY_FOREIGN_KEYS.index(join_con[0])
            column_idx_two = self.PRIMARY_FOREIGN_KEYS.index(join_con[2])
            list_joins_enc.append([1.0 if i in [column_idx_one, column_idx_two] else 0.0
                                   for i in range(len(self.PRIMARY_FOREIGN_KEYS))])

        list_predicates_enc: list[Tuple[list[float], list[float], float]] = []
        for condition in predicates_conditions:
            columns_condition = condition[0]
            alias, column_name = columns_condition.split(".")[0], columns_condition.split(".")[1]
            table_name = dict_alias_to_tablename[alias]
            column_caption = "{}.{}".format(table_name, column_name)

            one_hot_column = get_one_hot_from_list(column_caption, self.columns)
            one_hot_operator = get_one_hot_from_list(condition[1], self.OPERATORS)

            value: str = condition[2]
            if value.startswith("CAST('"):
                value = value.replace("CAST('", "").replace("' AS TIMESTAMP)", "")
                value_int = int(pd.to_datetime(value).value)  # type: ignore
            else:
                value_int = int(value)

            min_value = self.min_max_values[column_caption][0]
            max_value = self.min_max_values[column_caption][1]
            value_float = float((float(value_int) - min_value) / (max_value - min_value))
            list_predicates_enc.append((one_hot_column, one_hot_operator, value_float))

        data_entry = {
            "cardinality": initial_card,
            "tables_set": list_tables_enc,
            "joins_set": list_joins_enc,
            "predicates_set": list_predicates_enc
        }
        return data_entry, sql
