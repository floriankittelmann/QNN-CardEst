import json
import math
import os.path
from typing import Tuple

import numpy as np
import torch
from matplotlib import pyplot as plt
from torch import Tensor, nn
from torch.nn import Module, MSELoss
from torch.utils.data import DataLoader, Subset

from quantum_cardest.data.datasets.CaliHousingSqlFilterDataset import CaliHousingSqlFilterDataset
from quantum_cardest.data.datasets.SqlDataset import SqlDataset
from quantum_machine_learning.QiskitModel import QiskitModel
from quantum_machine_learning.metrics_helper import calc_q_error_per_sample


def plot_cards_diagram_new(
        _realcard: np.ndarray,
        _pred_card: np.ndarray,
        _caption: str,
        _ax
):
    sorted_indicies = _realcard.argsort()
    _realcard = _realcard[sorted_indicies]
    _pred_card = _pred_card[sorted_indicies]

    _ax.set_title(_caption)
    _ax.set_xlabel("# SQL")
    _ax.set_ylabel("Cardinality")

    _ax.plot(_pred_card, marker='o', label='pred card', linestyle='None')
    _ax.plot(_realcard, marker='s', label='real card', linestyle='None', markersize=3)
    return _ax


def get_random_init_params(nof_params: int) -> np.ndarray:
    lower_bound = -(1.0 / math.sqrt(nof_params))
    upper_bound = +(1.0 / math.sqrt(nof_params))
    init_param = np.random.rand(nof_params)
    init_param = init_param * (upper_bound - lower_bound)
    return init_param + lower_bound


def get_numpy_params_from_path(path_filename: str):
    with open(path_filename, 'rb') as f:
        params: np.ndarray = np.load(f)
    return params


def plot_cards_pytorch_model(
    model: nn.Module,
    dataset: SqlDataset,
    folder_name: str,
    ax_train,
    ax_val
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    path_json_file: str = os.path.join(folder_name, "train_val_idx.json")
    f = open(path_json_file, "r")
    data = json.loads(f.read())
    train_idx = data['train_idx']
    val_idx = data['val_idx']
    train_dataset = torch.utils.data.Subset(dataset, train_idx)
    val_dataset = torch.utils.data.Subset(dataset, val_idx)
    return plot_cardinalities_model(model, train_dataset, val_dataset, None, ax_train, ax_val)


def plot_cards_train(
    model: nn.Module,
    dataset: SqlDataset,
    folder_name: str
):
    path_json_file: str = os.path.join(folder_name, "train_val_idx.json")
    f = open(path_json_file, "r")
    data = json.loads(f.read())
    train_idx = data['train_idx']
    val_idx = data['val_idx']
    fig, axs = plt.subplots(1, 1, figsize=(12, 4))
    train_dataset = torch.utils.data.Subset(dataset, train_idx)
    val_dataset = torch.utils.data.Subset(dataset, val_idx)
    plot_cardinalities_model(model, train_dataset, val_dataset, None, axs, None)

def plot_cards_val(
    model: nn.Module,
    dataset: SqlDataset,
    folder_name: str
):
    path_json_file: str = os.path.join(folder_name, "train_val_idx.json")
    f = open(path_json_file, "r")
    data = json.loads(f.read())
    train_idx = data['train_idx']
    val_idx = data['val_idx']
    fig, axs = plt.subplots(1, 1, figsize=(12, 4))
    train_dataset = torch.utils.data.Subset(dataset, train_idx)
    val_dataset = torch.utils.data.Subset(dataset, val_idx)
    plot_cardinalities_model(model, train_dataset, val_dataset, None, None, axs)


def plot_cardinalities_sql_path(
        model: QiskitModel,
        dataset: SqlDataset,
        folder_name: str,
        np_filename: str,
        ax_train,
        ax_val
):
    path_json_file: str = os.path.join(folder_name, "train_val_idx.json")
    f = open(path_json_file, "r")
    data = json.loads(f.read())
    train_idx = data['train_idx']
    val_idx = data['val_idx']
    train_dataset = torch.utils.data.Subset(dataset, train_idx)
    val_dataset = torch.utils.data.Subset(dataset, val_idx)
    params = get_numpy_params_from_path(os.path.join(folder_name, np_filename))
    plot_cardinalities_model(model, train_dataset, val_dataset, params, ax_train, ax_val)


def plot_cardinalities_sql_idx(
        model: Module | QiskitModel,
        dataset: SqlDataset,
        train_idx: list[int],
        val_idx: list[int],
        params: np.ndarray,
        ax_train,
        ax_val
):
    train_dataset = torch.utils.data.Subset(dataset, train_idx)
    val_dataset = torch.utils.data.Subset(dataset, val_idx)
    plot_cardinalities_model(
        model,
        train_dataset,
        val_dataset,
        params,
        ax_train,
        ax_val
    )


def plot_cardinalities_model(
    _model: Module | QiskitModel,
    _train_dataset: SqlDataset | Subset,
    _test_dataset: SqlDataset | Subset,
    params: np.ndarray | None,
    ax_train,
    ax_val
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    train_dataloader = DataLoader(_train_dataset, batch_size=len(_train_dataset))
    test_dataloader = DataLoader(_test_dataset, batch_size=len(_test_dataset))

    def __plot_from_data(__data, __caption, __ax) -> Tuple[float, np.ndarray]:
        if isinstance(_model, Module):
            if len(__data) == 4:
                _, _joins, _predicates, __labels = __data
                # _tables = _tables.type(torch.FloatTensor)
                _joins = _joins.type(torch.FloatTensor)
                _predicates = _predicates.type(torch.FloatTensor)
                __labels = __labels.type(torch.FloatTensor)
                __outputs = _model(_joins, _predicates)
            elif len(__data) == 3:
                _list_idx, __inputs, __labels = __data
                __inputs = __inputs.type(torch.FloatTensor)
                __labels = __labels.type(torch.FloatTensor)
                __outputs = _model(__inputs)
            else:
                raise Exception("test")
            loss_fn = MSELoss(reduction='mean')
            __labels = __labels.reshape((__labels.size()[0], 1))
            loss = loss_fn(__outputs, __labels)
            q_errors = calc_q_error_per_sample(__labels.detach().numpy(), __outputs.detach().numpy())
            loss_item = loss.item()
        else:
            raise Exception("test")
            __outputs = _model.forward(_list_idx, __inputs, params)

        if isinstance(__outputs, Tensor):
            __outputs = __outputs.detach().numpy()
        __labels = __labels.detach().numpy()
        necessary_shape = (__outputs.shape[0],)

        __labels = __labels.reshape(necessary_shape)
        __outputs = __outputs.reshape(necessary_shape)

        plot_cards_diagram_new(
            __labels,
            __outputs,
            "{} Dataset / Cardinalities".format(__caption),
            __ax
        )
        return loss_item, q_errors

    train_mse: float = 0.0
    train_q_errors: np.ndarray = np.zeros((1, 1))
    if ax_train is not None:
        for data in train_dataloader:
            train_mse, train_q_errors = __plot_from_data(data, "Train", ax_train)
            break

    val_mse: float = 0.0
    val_q_errors: np.ndarray = np.zeros((1, 1))
    if ax_val is not None:
        for data in test_dataloader:
            val_mse, val_q_errors = __plot_from_data(data, "Val", ax_val)
            break
    return train_mse, val_mse, train_q_errors, val_q_errors
