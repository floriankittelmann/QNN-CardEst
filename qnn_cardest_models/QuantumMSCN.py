import torch
from qiskit import QuantumCircuit  # type: ignore
from qiskit.circuit import Parameter  # type: ignore
from qiskit.circuit.library import TwoLocal  # type: ignore
from qiskit_aer.primitives import Sampler  # type: ignore
from torch import nn
from .QuantumLayer import QuantumLayer


class QuantumMSCN(nn.Module):

    def __init__(self, reps_layers: int, reps_qnn: int, _sampler: Sampler):
        super().__init__()

        input_joins = QuantumCircuit(2)
        input_joins.h([0, 1])
        input_joins.crz(theta=Parameter("x1"), control_qubit=0, target_qubit=1)
        qnn_joins = TwoLocal(num_qubits=2, reps=reps_qnn, rotation_blocks="rx", entanglement_blocks="cz", entanglement="full").decompose()
        self.joins_layer: QuantumLayer = QuantumLayer(input_joins, qnn_joins, reps=reps_layers, calculate_input_grads=False,
                                                      sampler=_sampler)

        input_predicates = QuantumCircuit(2)
        input_predicates.h([0, 1])
        input_predicates.rz(phi=Parameter("x1"), qubit=0)
        input_predicates.rz(phi=Parameter("x2"), qubit=1)
        input_predicates.cry(theta=Parameter("x3"), control_qubit=0, target_qubit=1)
        qnn_predicates = TwoLocal(num_qubits=2, reps=reps_qnn, rotation_blocks="rx", entanglement_blocks="cz",
                                  entanglement="full").decompose()
        self.predicates_layer: QuantumLayer = QuantumLayer(input_predicates, qnn_predicates, reps=reps_layers,
                                                           calculate_input_grads=False, sampler=_sampler)

        input_outputlayer = QuantumCircuit(3)
        input_outputlayer.h(qubit=[0, 1, 2])
        input_outputlayer.compose(TwoLocal(num_qubits=3, reps=1, rotation_blocks="rz", entanglement_blocks="crx",
                                           entanglement="linear").decompose(), inplace=True)

        qnn_output = TwoLocal(num_qubits=3, reps=reps_qnn, rotation_blocks="rx", entanglement_blocks="cz",
                              entanglement="full").decompose()
        self.output_layer: nn.Sequential = nn.Sequential(
            QuantumLayer(input_outputlayer, qnn_output, reps=reps_layers, calculate_input_grads=True, sampler=_sampler),
            nn.Linear(2**3, 1),
            nn.Sigmoid()
        )

    def mean_and_resize(self, x: torch.Tensor):
        return torch.mean(x, axis=1)  # type: ignore

    def forward(self, joins: torch.Tensor, predicates: torch.Tensor):
        joins = self.joins_layer(joins)
        joins = self.mean_and_resize(joins)

        predicates = self.predicates_layer(predicates)
        predicates = self.mean_and_resize(predicates)

        concat_tensor = torch.cat((joins, predicates), dim=-1)
        return self.output_layer(concat_tensor)
