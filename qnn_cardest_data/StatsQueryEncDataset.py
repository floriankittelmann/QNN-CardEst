import json
import os
from typing import Tuple
import numpy as np
from pkg_root_path import get_root_path
from .SqlDataset import SqlDataset
from .StatsDatasetGenerationQueryEncoding import StatsDatasetGenerationQueryEncoding


def get_normed_value_by_bitstring(one_hot_v: list[float]) -> float:
    return get_value_from_bitstring(one_hot_v) / get_value_from_bitstring([1 for _ in range(len(one_hot_v))])


def get_value_from_bitstring(one_hot_v: list[float]) -> float:
    bit_value = 0.0
    for i, value_list in enumerate(one_hot_v):
        if value_list not in [1.0, 0.0]:
            raise Exception("invalid")
        if value_list == 1:
            bit_value = bit_value + 2 ** i
    return bit_value


def get_combination_encoded(vector: list[float], possible_ones_in_vector: int) -> float:
    # get index by value of the entries which have a 1.0
    tuple_indices: Tuple | Tuple[int] | Tuple[int, int] = ()
    for i in range(len(vector)):
        if vector[i] == 1.0:
            index_to_append = i + 1
            if len(tuple_indices) < possible_ones_in_vector:
                tuple_indices = tuple_indices + (index_to_append,)
            else:
                raise Exception("this should not happen")

    # check that there are only 2
    if len(tuple_indices) != possible_ones_in_vector:
        raise Exception("should have exactly 2 indices which are exactly 1.0")

    # create list[Tuple] with all combinations
    if possible_ones_in_vector == 2:
        all_combinations = []
        for i in range(len(vector)):
            for j in range(i, len(vector)):
                if i != j:
                    all_combinations.append((i + 1, j + 1))
    elif possible_ones_in_vector == 1:
        all_combinations = [(i + 1,) for i in range(len(vector))]
    else:
        raise Exception("just supported 2 or 1 possible ones in vector")

    # get argument which has this combination
    index_of_tuple = all_combinations.index(tuple_indices)
    index_of_tuple = index_of_tuple + 1

    highest_number = len(all_combinations)
    return float(index_of_tuple) / float(highest_number)


class StatsQueryEncDataset(SqlDataset):
    LENGTH_JOIN_VECTOR = len(StatsDatasetGenerationQueryEncoding.PRIMARY_FOREIGN_KEYS)
    LENGTH_PREDICATE_VECTOR = 43 + len(StatsDatasetGenerationQueryEncoding.OPERATORS) + 1

    MODE_ONE_HOT_ENCODED = 1
    MODE_BIT_STRING_NUMERIC_ENCODED = 2
    MODE_COMBINATION_NUMERIC_ENCODED = 3

    def __init__(self, encoding_mode: int):
        filename = "query-encoding-without-samples.json"
        print(filename)
        f = open(os.path.join(get_root_path(), "datasets", filename))
        all_json = json.load(f)
        data_of_json: dict = all_json['data']

        max_join_set = 0
        max_predicates_set = 0
        for sql in data_of_json.keys():
            data = data_of_json[sql]
            join_set: list[list[float]] = data["joins_set"]
            predicates_set: list[Tuple[list[float], list[float], float]] = data["predicates_set"]
            if len(join_set) > max_join_set:
                max_join_set = len(join_set)
            if len(predicates_set) > max_predicates_set:
                max_predicates_set = len(predicates_set)

        cardinalities: list[float] = []

        self.__encoding_mode = encoding_mode
        if encoding_mode == self.MODE_ONE_HOT_ENCODED:
            self.length_join_v = self.LENGTH_JOIN_VECTOR
            self.length_predicates_v = self.LENGTH_PREDICATE_VECTOR
        elif (encoding_mode == self.MODE_BIT_STRING_NUMERIC_ENCODED or
              encoding_mode == self.MODE_COMBINATION_NUMERIC_ENCODED):
            self.length_join_v = 1
            self.length_predicates_v = 3
        else:
            raise Exception("please choose an encoding mode that exists")

        shape_joins = (0, max_join_set, self.length_join_v)
        shape_predicates = (0, max_predicates_set, self.length_predicates_v)

        print("Shape joins: {}".format(shape_joins))
        print("Predicates joins: {}".format(shape_predicates))

        self.__join: np.ndarray = np.zeros(shape_joins)
        self.__predicates: np.ndarray = np.zeros(shape_predicates)

        for sql in data_of_json.keys():
            data = data_of_json[sql]
            cardinalities.append(float(data['cardinality']))

            self.__join = np.concatenate([
                self.__join,
                self.__get_join_set_from_the_data(data, max_join_set)
            ])

            self.__predicates = np.concatenate([
                self.__predicates,
                self.__get_predicates_set_from_the_data(data, max_predicates_set)
            ])

        card_np = np.array(cardinalities)
        card_np = np.log10(card_np)
        max_value = np.max(card_np)
        self.max_value = max_value
        print("Dataset Normalized by Value: {}".format(max_value))
        card_np = card_np / max_value
        self.__cardinalities = card_np

    def __get_join_set_from_the_data(self, data, max_join_set) -> np.ndarray:
        join_set: list[list[float]] = data["joins_set"]
        join_set_finally = np.zeros((1, max_join_set, self.length_join_v))
        for i, join_v in enumerate(join_set):
            if self.__encoding_mode == self.MODE_ONE_HOT_ENCODED:
                value = np.array(join_v)
            elif self.__encoding_mode == self.MODE_BIT_STRING_NUMERIC_ENCODED:
                value = np.array(get_normed_value_by_bitstring(join_v)).reshape((1, 1))
            elif self.__encoding_mode == self.MODE_COMBINATION_NUMERIC_ENCODED:
                value = np.array(get_combination_encoded(join_v, 2)).reshape((1, 1))
            else:
                raise Exception("the encoding mode is not implemented")
            join_set_finally[0, i] = value

        return join_set_finally

    def __get_predicates_set_from_the_data(self, data, max_predicates_set) -> np.ndarray:
        predicates_set: list[Tuple[list[float], list[float], float]] = data["predicates_set"]
        predicates_set_finally = np.zeros((1, max_predicates_set, self.length_predicates_v))

        for i, data_tuple in enumerate(predicates_set):
            column_vector: list[float]
            operator_vector: list[float]
            predicate_value: float
            column_vector, operator_vector, predicate_value = data_tuple
            value: float | np.ndarray
            if self.__encoding_mode == self.MODE_ONE_HOT_ENCODED:
                data_raw: list[float] = []
                for value in column_vector:
                    data_raw.append(value)
                for value in operator_vector:
                    data_raw.append(value)
                data_raw.append(predicate_value)
                value = np.array(data_raw)
            elif self.__encoding_mode == self.MODE_BIT_STRING_NUMERIC_ENCODED:
                column_value = get_normed_value_by_bitstring(column_vector)
                operator_value = get_normed_value_by_bitstring(operator_vector)
                value = np.array([column_value, operator_value, predicate_value]).reshape((1, 3))  # type: ignore
            elif self.__encoding_mode == self.MODE_COMBINATION_NUMERIC_ENCODED:
                column_value = get_combination_encoded(column_vector, 1)
                operator_value = get_combination_encoded(operator_vector, 1)
                value = np.array([column_value, operator_value, predicate_value]).reshape((1, 3))  #
            else:
                raise Exception("the encoding mode is not implemented")
            predicates_set_finally[0, i] = value

        return predicates_set_finally

    def __getitem__(self, idx: int) -> Tuple[int, np.ndarray, np.ndarray, float]:
        return idx, self.__join[idx], self.__predicates[idx], self.__cardinalities[idx]

    def __len__(self) -> int:
        return len(self.__cardinalities)
