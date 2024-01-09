import math
from typing import Tuple

import torch
from qiskit import QuantumCircuit  # type: ignore
from qiskit.circuit import Parameter  # type: ignore
from qiskit.circuit.library import TwoLocal  # type: ignore
from qiskit_aer.primitives import Sampler  # type: ignore
from torch import nn
from .QuantumLayer import QuantumLayer


def preprocessing_resize(x: torch.Tensor) -> torch.Tensor:
    threshold_resize = 0.05
    return x * (2.0 * math.pi - threshold_resize)


def get_joins_qc(reps_qnn: int, qnn_rotation_block: str | list[str], nof_qubits: int = 2,
                 qnn_entanglement_method: str = "full") -> tuple[
    QuantumCircuit, QuantumCircuit]:
    if nof_qubits < 2:
        raise Exception("not possible")
    input_joins = QuantumCircuit(nof_qubits)
    input_joins.rz(phi=Parameter("x1"), qubit=0)
    input_joins.rz(phi=Parameter("x2"), qubit=1)
    input_joins.cx(control_qubit=0, target_qubit=1)
    if nof_qubits > 2:
        input_joins.compose(TwoLocal(num_qubits=nof_qubits, reps=1, rotation_blocks=None,
                                     entanglement_blocks="cz",
                                     entanglement="linear").decompose(), inplace=True)
    qnn_joins = TwoLocal(num_qubits=nof_qubits, reps=reps_qnn, rotation_blocks=qnn_rotation_block,
                         entanglement_blocks="cz",
                         entanglement=qnn_entanglement_method).decompose()
    return input_joins, qnn_joins


def get_predicates_qc(
        reps_qnn: int,
        qnn_rotation_block: str | list[str],
        nof_qubits: int = 2,
        qnn_entanglement_method: str = "full"
) -> tuple[QuantumCircuit, QuantumCircuit]:
    if nof_qubits < 2:
        raise Exception("not possible")
    input_predicates = QuantumCircuit(nof_qubits)
    input_predicates.rz(phi=Parameter("x1"), qubit=0)
    input_predicates.rz(phi=Parameter("x2"), qubit=1)
    input_predicates.cry(theta=Parameter("x3"), control_qubit=0, target_qubit=1)
    if nof_qubits > 2:
        input_predicates.compose(TwoLocal(num_qubits=nof_qubits, reps=1, rotation_blocks=None,
                                          entanglement_blocks="cz",
                                          entanglement="linear").decompose(), inplace=True)
    qnn_predicates = TwoLocal(num_qubits=nof_qubits, reps=reps_qnn, rotation_blocks=qnn_rotation_block,
                              entanglement_blocks="cz",
                              entanglement=qnn_entanglement_method).decompose()
    return input_predicates, qnn_predicates


def get_output_qc(reps_qnn: int, qnn_rotation_block: str | list[str]):
    return (TwoLocal(num_qubits=3, reps=1, rotation_blocks="rz", entanglement_blocks="crx",
                     entanglement="linear", parameter_prefix="x"),
            TwoLocal(num_qubits=3, reps=reps_qnn, rotation_blocks=qnn_rotation_block, entanglement_blocks="cz",
                     entanglement="full")
            )


def mean_and_resize(x: torch.Tensor):
    return torch.mean(x, axis=1)  # type: ignore


class QuantumMSCN(nn.Module):

    def __init__(self, reps_layers: int, reps_qnn: int, _sampler: Sampler, qnn_rotation_block: str | list[str] = "rx"):
        super().__init__()
        input_joins, qnn_joins = get_joins_qc(reps_qnn, qnn_rotation_block)
        self.joins_layer: QuantumLayer = QuantumLayer(input_joins, qnn_joins, reps=reps_layers,
                                                      calculate_input_grads=False,
                                                      sampler=_sampler)

        input_predicates, qnn_predicates = get_predicates_qc(reps_qnn, qnn_rotation_block)
        self.predicates_layer: QuantumLayer = QuantumLayer(input_predicates, qnn_predicates, reps=reps_layers,
                                                           calculate_input_grads=False,
                                                           sampler=_sampler)

        input_outputlayer = QuantumCircuit(3)
        input_out, out_qnn = get_output_qc(reps_qnn, qnn_rotation_block)
        input_outputlayer.compose(input_out.decompose(), inplace=True)

        qnn_output = out_qnn.decompose()
        self.output_qnn: QuantumLayer = QuantumLayer(input_outputlayer, qnn_output, reps=reps_layers,
                                                     calculate_input_grads=True, sampler=_sampler, resize_outputs=True)
        self.output_encoding: nn.Sequential = nn.Sequential(
            nn.Linear(2 ** 3, 1),
            nn.Sigmoid()
        )

    def forward(self, joins: torch.Tensor, predicates: torch.Tensor):
        joins = preprocessing_resize(joins)
        joins = self.joins_layer(joins)
        joins = mean_and_resize(joins)

        predicates = preprocessing_resize(predicates)
        predicates = self.predicates_layer(predicates)
        predicates = mean_and_resize(predicates)

        concat_tensor = torch.cat((joins, predicates), dim=-1)
        concat_tensor = preprocessing_resize(concat_tensor)
        out = self.output_qnn(concat_tensor)
        out = out * 2.0 - 1.0
        return self.output_encoding(out)
