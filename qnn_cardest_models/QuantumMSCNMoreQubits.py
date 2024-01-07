import torch
from qiskit import QuantumCircuit
from qiskit.circuit.library import TwoLocal
from torch import nn

from qnn_cardest_models.QuantumLayer import QuantumLayer
from qnn_cardest_models.QuantumMSCN import get_joins_qc, get_predicates_qc, preprocessing_resize, mean_and_resize
from qnn_cardest_utils.simulator_helper import get_cpu_sampler


class QuantumMSCNMoreQubits(nn.Module):

    def __init__(self, reps_layers: int, reps_qnn: int, entanglement_method_join_pred: str = "full"):
        _sampler = get_cpu_sampler()
        super().__init__()
        input_joins, qnn_joins = get_joins_qc(reps_qnn, "rx", nof_qubits=4,
                                              qnn_entanglement_method=entanglement_method_join_pred)
        self.joins_layer: QuantumLayer = QuantumLayer(input_joins, qnn_joins, reps=reps_layers,
                                                      calculate_input_grads=False,
                                                      sampler=_sampler)

        input_predicates, qnn_predicates = get_predicates_qc(reps_qnn, "rx", nof_qubits=4,
                                                             qnn_entanglement_method=entanglement_method_join_pred)
        self.predicates_layer: QuantumLayer = QuantumLayer(input_predicates, qnn_predicates, reps=reps_layers,
                                                           calculate_input_grads=False,
                                                           sampler=_sampler)

        input_outputlayer = QuantumCircuit(8)
        input_outputlayer.compose(TwoLocal(num_qubits=8, reps=1, rotation_blocks=["rz", "rx", "ry"],
                                           entanglement_blocks="crx", entanglement="circular",
                                           skip_final_rotation_layer=True).decompose(), inplace=True)

        qnn_output = TwoLocal(num_qubits=8, reps=reps_qnn, rotation_blocks="rx",
                              entanglement_blocks="cz",
                              entanglement="sca").decompose()
        self.output_qnn: QuantumLayer = QuantumLayer(input_outputlayer, qnn_output, reps=reps_layers,
                                                     calculate_input_grads=True, sampler=_sampler,
                                                     resize_outputs=False)
        self.output_encoding: nn.Sequential = nn.Sequential(
            nn.Linear(2 ** 8, 1),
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
