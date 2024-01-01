import torch
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import TwoLocal
from qiskit_machine_learning.neural_networks import SamplerQNN
from torch import nn

from qnn_cardest_models.CustomTorchConnector import CustomTorchConnector
from qnn_cardest_models.QuantumLayer import make_circuit
from qnn_cardest_models.QuantumMSCN import get_joins_qc, get_predicates_qc, preprocessing_resize, mean_and_resize
from qnn_cardest_utils.simulator_helper import get_cpu_sampler


class QuFullCardEst(nn.Module):

    def __init__(self, reps_qnn_input: int = 2, reps_layers_input=2, reps_out_qnn=2):
        super().__init__()

        input_joins, qnn_joins = get_joins_qc(reps_qnn_input, "rx")
        qc_joins, input_params_joins, qnn_params_joins = make_circuit(S_x=input_joins, U_theta=qnn_joins,
                                                                      reps=reps_layers_input)

        input_predicates, qnn_predicates = get_predicates_qc(reps_qnn_input, "rx")
        qc_predicates, input_params_predicates, qnn_params_predicates = make_circuit(
            S_x=input_predicates, U_theta=qnn_predicates, reps=reps_layers_input,
            start_input_number=len(input_params_joins),
            start_param_number=len(qnn_params_joins))

        qc = QuantumCircuit(4)
        qc.compose(qc_joins, qubits=[0, 1], inplace=True)
        qc.compose(qc_predicates, qubits=[2, 3], inplace=True)

        out_qc = TwoLocal(num_qubits=4, reps=reps_out_qnn, rotation_blocks="rx", entanglement_blocks="cz",
                          entanglement="full", parameter_prefix="psi").decompose()
        start_number = len(qnn_params_joins) + len(qnn_params_predicates)
        params_out_layer = [Parameter("θ[{}]".format(i)) for i in
                            range(start_number, start_number + out_qc.num_parameters)]
        out_qc.assign_parameters(params_out_layer, inplace=True)
        qc.compose(out_qc, qubits=[0, 1, 2, 3], inplace=True)

        input_params = input_params_joins + input_params_predicates
        parameter_params = qnn_params_joins + qnn_params_predicates + params_out_layer

        qc.measure_all()
        self.qc: QuantumCircuit = qc.copy()
        sampler_qnn: SamplerQNN = SamplerQNN(
            circuit=self.qc,
            sampler=get_cpu_sampler(),
            input_params=input_params,
            weight_params=parameter_params,
            interpret=lambda x: x,
            output_shape=2 ** self.qc.num_qubits,
            input_gradients=False
        )
        self.qnn_layer: nn.Module = CustomTorchConnector(sampler_qnn)

        self.out_model = nn.Sequential(
            nn.Linear(2 ** 4, 1),
            nn.Sigmoid()
        )

    def forward(self, joins: torch.Tensor, predicates: torch.Tensor):
        joins = preprocessing_resize(joins)
        predicates = preprocessing_resize(predicates)

        predicates_shape = predicates.size()
        joins_shape = joins.size()

        batch_size = predicates_shape[0]
        set_size = max(predicates_shape[1], joins_shape[1])
        input_size = predicates_shape[2] + joins_shape[2]
        input_zero_padded = torch.zeros((batch_size, set_size, input_size))
        input_zero_padded[:, 0:joins_shape[1], 0:joins_shape[2]] = joins
        input_zero_padded[:, :, joins_shape[2]:input_size] = predicates

        hidden_state = self.qnn_layer(input_zero_padded)
        hidden_state = mean_and_resize(hidden_state)
        hidden_state = hidden_state * 2.0 - 1.0
        return self.out_model(hidden_state)
