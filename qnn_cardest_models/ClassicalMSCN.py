import torch
from torch import nn

from qnn_cardest_data.StatsQueryEncDataset import StatsQueryEncDataset


class ClassicalMSCN(nn.Module):
    def __init__(self, nof_hidden_layers: int, encoding_mode: int):
        super().__init__()
        if encoding_mode == StatsQueryEncDataset.MODE_ONE_HOT_ENCODED:
            input_dim_join = 14
            input_dim_predicate = 49
        elif encoding_mode == StatsQueryEncDataset.MODE_BIT_STRING_NUMERIC_ENCODED:
            input_dim_join = 1
            input_dim_predicate = 3
        elif encoding_mode == StatsQueryEncDataset.MODE_COMBINATION_NUMERIC_ENCODED:
            input_dim_join = 2
            input_dim_predicate = 3
        else:
            raise Exception("invalid encoding mode")
        self.join_set = nn.Sequential(
            nn.Linear(input_dim_join, nof_hidden_layers),
            nn.ReLU(),
            nn.Linear(nof_hidden_layers, nof_hidden_layers),
            nn.ReLU()
        )

        self.predicates_set = nn.Sequential(
            nn.Linear(input_dim_predicate, nof_hidden_layers),
            nn.ReLU(),
            nn.Linear(nof_hidden_layers, nof_hidden_layers),
            nn.ReLU()
        )

        self.out_layer = nn.Sequential(
            nn.Linear(2 * nof_hidden_layers, nof_hidden_layers),
            nn.ReLU(),
            nn.Linear(nof_hidden_layers, 1),
            nn.Sigmoid()
        )

    def mean_and_resize(self, x: torch.Tensor):
        return torch.mean(x, axis=1)  # type: ignore

    def forward(self, joins: torch.Tensor, predicates: torch.Tensor):
        joins = self.join_set(joins)
        joins = self.mean_and_resize(joins)

        predicates = self.predicates_set(predicates)
        predicates = self.mean_and_resize(predicates)

        concat_tensor = torch.cat((joins, predicates), dim=-1)
        return self.out_layer(concat_tensor)
