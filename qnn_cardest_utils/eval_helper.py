import json
import math
import os.path
from typing import Tuple
import numpy as np
import torch
from matplotlib import pyplot as plt
from torch import nn
from torch.nn import Module, MSELoss
from torch.utils.data import DataLoader, Subset
from qnn_cardest_data.SqlDataset import SqlDataset
from qnn_cardest_data.StatsQueryEncDataset import StatsQueryEncDataset


def get_cardinality_from_prediction(prediction_or_label: np.array, dataset: StatsQueryEncDataset) -> np.array:
    # inverse normalisation
    inverted_norm = prediction_or_label * dataset.max_value
    # inverse log10 operation
    inverted_log = 10 ** inverted_norm
    return inverted_log


def get_q_errors(
        model: nn.Module,
        dataset: StatsQueryEncDataset
):
    dataloader_whole_dataset = DataLoader(dataset, batch_size=len(dataset), shuffle=False)

    idx: torch.Tensor = torch.randn((2, 1))
    y_pred: torch.Tensor = torch.randn((1, 1))
    labels: torch.Tensor = torch.randn((3, 1))
    for data in dataloader_whole_dataset:
        _, y_pred, labels = forward_and_return_data(data, model)
        break

    pred_cardinalities = get_cardinality_from_prediction(y_pred.detach().numpy(), dataset)
    real_cardinalities = get_cardinality_from_prediction(labels.detach().numpy(), dataset)

    q_errors_per_sample = calc_q_error_per_sample(real_cardinalities, pred_cardinalities)
    return [
        np.percentile(q_errors_per_sample, 50),
        np.percentile(q_errors_per_sample, 90),
        np.percentile(q_errors_per_sample, 99)
    ]


def calc_q_error_per_sample(real_card: np.ndarray, pred_card: np.ndarray) -> np.ndarray:
    batch_size = real_card.shape[0]
    shape = (batch_size, 1)
    real_card_reshaped = real_card.reshape(shape)
    pred_card_reshaped = pred_card.reshape(shape)

    intermediate_result = np.concatenate([
        real_card_reshaped / pred_card_reshaped,
        pred_card_reshaped / real_card_reshaped
    ], axis=1)

    return np.max(intermediate_result, axis=1)


def plot_cards_diagram_new(
        real_card: np.ndarray,
        pred_card: np.ndarray,
        caption: str,
        ax
):
    sorted_indicies = real_card.argsort()
    real_card = real_card[sorted_indicies]
    pred_card = pred_card[sorted_indicies]

    ax.set_title(caption)
    ax.set_xlabel("# SQL")
    ax.set_ylabel("Cardinality")

    ax.plot(pred_card, marker='o', label='pred card', linestyle='None')
    ax.plot(real_card, marker='s', label='real card', linestyle='None', markersize=3)
    return ax


def plot_cards_pytorch_model(
        model: nn.Module,
        dataset: SqlDataset,
        folder_name: str,
        ax_train,
        ax_val
) -> Tuple[float, float]:
    train_dataset, val_dataset = get_train_val_dataset(dataset, folder_name)
    return plot_cardinalities_model(model, train_dataset, val_dataset, ax_train, ax_val)


def get_train_val_dataset(
        dataset: SqlDataset,
        folder_name: str,
):
    path_json_file: str = os.path.join(folder_name, "train_val_idx.json")
    f = open(path_json_file, "r")
    data = json.loads(f.read())
    train_idx = data['train_idx']
    val_idx = data['val_idx']
    train_dataset = torch.utils.data.Subset(dataset, train_idx)
    val_dataset = torch.utils.data.Subset(dataset, val_idx)
    return train_dataset, val_dataset


def plot_cards_train(
        model: nn.Module,
        dataset: SqlDataset,
        folder_name: str
):
    train_dataset, val_dataset = get_train_val_dataset(dataset, folder_name)
    fig, axs = plt.subplots(1, 1, figsize=(12, 4))
    plot_cardinalities_model(model, train_dataset, val_dataset, axs, None)


def plot_cards_val(
        model: nn.Module,
        dataset: SqlDataset,
        folder_name: str
):
    train_dataset, val_dataset = get_train_val_dataset(dataset, folder_name)
    fig, axs = plt.subplots(1, 1, figsize=(12, 4))
    plot_cardinalities_model(model, train_dataset, val_dataset, None, axs)


def forward_and_return_data(data_samples, model: Module):
    _, _joins, _predicates, __labels = data_samples
    _joins = _joins.type(torch.FloatTensor)
    _predicates = _predicates.type(torch.FloatTensor)
    __labels = __labels.type(torch.FloatTensor)
    __outputs = model(_joins, _predicates)
    loss_fn = MSELoss(reduction='mean')
    __labels = __labels.reshape((__labels.size()[0], 1))
    loss = loss_fn(__outputs, __labels)
    loss_item = loss.item()
    return loss_item, __outputs, __labels


def plot_from_data(data_samples, model: Module, caption, ax) -> float:
    loss_item, outputs, labels = forward_and_return_data(data_samples, model)
    outputs = outputs.detach().numpy()
    labels = labels.detach().numpy()
    necessary_shape = (outputs.shape[0],)
    labels = labels.reshape(necessary_shape)
    outputs = outputs.reshape(necessary_shape)
    plot_cards_diagram_new(
        labels,
        outputs,
        "{} Dataset / Cardinalities".format(caption),
        ax
    )
    return loss_item


def plot_cardinalities_model(
        model: Module,
        train_dataset: SqlDataset | Subset,
        test_dataset: SqlDataset | Subset,
        ax_train,
        ax_val
) -> Tuple[float, float]:
    train_dataloader = DataLoader(train_dataset, batch_size=len(train_dataset))
    test_dataloader = DataLoader(test_dataset, batch_size=len(test_dataset))

    train_mse: float = 0.0
    if ax_train is not None:
        for data in train_dataloader:
            train_mse = plot_from_data(data, model, "Train", ax_train)
            break

    val_mse: float = 0.0
    if ax_val is not None:
        for data in test_dataloader:
            val_mse = plot_from_data(data, model, "Val", ax_val)
            break
    return train_mse, val_mse
