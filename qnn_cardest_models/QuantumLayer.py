import math

import torch
from qiskit import QuantumCircuit  # type: ignore
from qiskit.circuit import Parameter  # type: ignore
from qiskit.primitives import BaseSampler  # type: ignore
from qiskit_machine_learning.neural_networks import SamplerQNN
from torch import nn
from .CustomTorchConnector import CustomTorchConnector


def make_circuit(
    S_x: QuantumCircuit,
    U_theta: QuantumCircuit,
    reps: int,
    use_hadarmard_gate_in_the_beginning: bool = True,
    start_input_number: int = 0,
    start_param_number: int = 0
) -> tuple[QuantumCircuit, list[Parameter], list[Parameter]]:
    nof_qubits: int = S_x.num_qubits
    qc: QuantumCircuit = QuantumCircuit(nof_qubits)
    if use_hadarmard_gate_in_the_beginning:
        qc.h([i for i in range(nof_qubits)])

    input_params = [Parameter("x[{}]".format(i)) for i in range(start_input_number,
                                                                S_x.num_parameters + start_input_number)]
    parameter_params = [Parameter("θ[{}]".format(i)) for i in range(start_param_number,
                                                                    U_theta.num_parameters * reps + start_param_number)]

    for i in range(reps):
        cur_x = S_x.copy()
        cur_x = cur_x.assign_parameters(input_params)
        qc = qc.compose(cur_x)
        qc.barrier()
        cur_theta = U_theta.copy()
        cur_theta = cur_theta.assign_parameters(
            parameter_params[i * U_theta.num_parameters:(i + 1) * U_theta.num_parameters])
        qc = qc.compose(cur_theta)
        qc.barrier()
    return qc.copy(), input_params, parameter_params


class QuantumLayer(nn.Module):

    def __init__(
        self,
        S_x: QuantumCircuit,
        U_theta: QuantumCircuit,
        reps: int,
        calculate_input_grads: bool,
        sampler: BaseSampler,
        use_hadarmard_gate_in_the_beginning: bool = True,
        resize_outputs: bool = False
    ):
        super().__init__()
        if reps < 1:
            raise Exception("reps should be minimum 1")

        self.resize_outputs = resize_outputs

        qc, input_params, parameter_params = make_circuit(
            S_x=S_x, U_theta=U_theta, reps=reps,
            use_hadarmard_gate_in_the_beginning=use_hadarmard_gate_in_the_beginning)

        qc.measure_all()
        self.qc: QuantumCircuit = qc.copy()
        sampler_qnn: SamplerQNN = SamplerQNN(
            circuit=qc,
            sampler=sampler,
            input_params=input_params,
            weight_params=parameter_params,
            interpret=lambda x: x,
            output_shape=2 ** self.qc.num_qubits,
            input_gradients=calculate_input_grads
        )
        self.qnn_layer: nn.Module = CustomTorchConnector(sampler_qnn)  # type: ignore

    def get_circuit(self):
        return self.qc

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.qnn_layer(x)  # type: ignore
        if self.resize_outputs:
            x = x * 2.0
        return x
