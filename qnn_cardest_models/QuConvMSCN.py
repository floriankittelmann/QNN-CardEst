import numpy as np
import torch
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit_machine_learning.neural_networks import SamplerQNN
from torch import nn

from qnn_cardest_models.CustomTorchConnector import CustomTorchConnector
from qnn_cardest_models.QuantumMSCN import get_joins_qc, get_predicates_qc, preprocessing_resize, mean_and_resize
from qnn_cardest_utils.simulator_helper import get_cpu_sampler


def get_pool_circuit(param_nr: int):
    target = QuantumCircuit(2)
    target.rz(-np.pi / 2, 1)
    target.cx(1, 0)
    target.rz(Parameter("θ[{}]".format(param_nr)), 0)
    param_nr = param_nr + 1
    target.ry(Parameter("θ[{}]".format(param_nr)), 1)
    param_nr = param_nr + 1
    target.cx(0, 1)
    target.ry(Parameter("θ[{}]".format(param_nr)), 1)
    param_nr = param_nr + 1
    return target, param_nr


def get_conv_circuit(param_nr: int):
    target = QuantumCircuit(2)
    target.rz(-np.pi / 2, 1)
    target.cx(1, 0)
    target.rz(Parameter("θ[{}]".format(param_nr)), 0)
    param_nr += 1
    target.ry(Parameter("θ[{}]".format(param_nr)), 1)
    param_nr += 1
    target.cx(0, 1)
    target.ry(Parameter("θ[{}]".format(param_nr)), 1)
    param_nr += 1
    target.cx(1, 0)
    target.rz(np.pi / 2, 0)
    return target, param_nr


def add_pool_from_2qubits_to_1qubit(qc: QuantumCircuit, param_nr: int):
    num_qubits = qc.num_qubits
    if num_qubits < 2:
        raise Exception("should have min 2 qubits")
    list_indices = [(0, 1)]
    qc_instrunction = QuantumCircuit(2)
    for indices in list_indices:
        circ, param_nr = get_pool_circuit(param_nr)
        qc_instrunction.compose(circ, [indices[0], indices[1]], inplace=True)
        qc_instrunction.barrier()

    qubits_to_append = [num_qubits - 2, num_qubits - 1]
    qc.compose(qc_instrunction.to_instruction(label="Pool"), qubits_to_append, inplace=True)
    return qc, param_nr


def add_pool_from_4qubits_to_2qubits(qc: QuantumCircuit, param_nr: int):
    num_qubits = qc.num_qubits
    if num_qubits < 4:
        raise Exception("should have min 4 qubits")
    list_indices = [(0, 2), (1, 3)]
    qc_instrunction = QuantumCircuit(4)
    for indices in list_indices:
        circ, param_nr = get_pool_circuit(param_nr)
        qc_instrunction.compose(circ, [indices[0], indices[1]], inplace=True)
        qc_instrunction.barrier()

    qubits_to_append = [num_qubits - 4, num_qubits - 3, num_qubits - 2, num_qubits - 1]
    qc.compose(qc_instrunction.to_instruction(label="Pool"), qubits_to_append, inplace=True)
    return qc, param_nr


def add_conv_layer_on_last_4qubits(qc: QuantumCircuit, param_nr: int):
    num_qubits = qc.num_qubits
    if num_qubits < 4:
        raise Exception("should have min 4 qubits")
    list_indices = [(0, 1), (2, 3), (1, 2), (0, 3)]
    qc_instrunction = QuantumCircuit(4)
    for indices in list_indices:
        circ, param_nr = get_conv_circuit(param_nr)
        qc_instrunction.compose(circ, [indices[0], indices[1]], inplace=True)
        qc_instrunction.barrier()

    qubits_to_append = [num_qubits - 4, num_qubits - 3, num_qubits - 2, num_qubits - 1]
    qc.compose(qc_instrunction.to_instruction(label="Conv"), qubits_to_append, inplace=True)
    return qc, param_nr


def add_conv_layer_on_last_2qubits(qc: QuantumCircuit, param_nr: int):
    num_qubits = qc.num_qubits
    if num_qubits < 2:
        raise Exception("should have min 2 qubits")
    qc_instrunction = QuantumCircuit(2)
    circ, param_nr = get_conv_circuit(param_nr)
    qc_instrunction.compose(circ, [0, 1], inplace=True)
    qc_instrunction.barrier()
    qc.compose(qc_instrunction.to_instruction(label="Conv"), [num_qubits - 2, num_qubits - 1], inplace=True)
    return qc, param_nr


def get_4_qubits_conv_pool():
    param_nr = 0
    qc = QuantumCircuit(4, 1)
    qc, param_nr = add_conv_layer_on_last_4qubits(qc, param_nr)
    qc, param_nr = add_pool_from_4qubits_to_2qubits(qc, param_nr)
    qc, param_nr = add_conv_layer_on_last_2qubits(qc, param_nr)
    qc, _ = add_pool_from_2qubits_to_1qubit(qc, param_nr)
    qc.measure(3, 0)
    return qc


def get_torch_connector(
        qc: QuantumCircuit,
        calculate_input_grads: bool,
        input_params,
        parameter_params
) -> nn.Module:
    sampler_qnn: SamplerQNN = SamplerQNN(
        circuit=qc,
        sampler=get_cpu_sampler(),
        input_params=input_params,
        weight_params=parameter_params,
        interpret=lambda x: x,
        output_shape=2 ** qc.num_clbits,
        input_gradients=calculate_input_grads
    )
    qnn_layer: nn.Module = CustomTorchConnector(sampler_qnn)
    return qnn_layer


def get_qc_and_torch_sequential(input_qc: QuantumCircuit, calc_input_grads: bool) -> tuple[
    QuantumCircuit, nn.Module]:
    qu_conv_circ = get_4_qubits_conv_pool()
    qc = QuantumCircuit(4)
    qc.h([0, 1, 2, 3])
    index_append = [i for i in range(input_qc.num_qubits)]
    qc.compose(input_qc, index_append, inplace=True)
    qc.compose(qu_conv_circ, [0, 1, 2, 3], inplace=True)
    qnn: nn.Module = get_torch_connector(
        qc,
        calc_input_grads,
        input_qc.parameters,
        qu_conv_circ.parameters
    )
    return qc, qnn


class ResizeAfterCircuit(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor):
        return x * 2.0 - 1.0


class QuConvMSCN(nn.Module):
    def __init__(self):
        super().__init__()

        input_qc_joins, _ = get_joins_qc(reps_qnn=1, qnn_rotation_block="rx")
        self.join_set_qc: QuantumCircuit
        self.__joins_qnn: nn.Module
        self.join_set_qc, self.__joins_qnn = get_qc_and_torch_sequential(input_qc_joins, False)

        predicates_input_qc, _ = get_predicates_qc(reps_qnn=1, qnn_rotation_block="rx")
        self.predicates_set_qc: QuantumCircuit
        self.__predicates_qnn: nn.Module
        self.predicates_set_qc, self.__predicates_qnn = get_qc_and_torch_sequential(predicates_input_qc,
                                                                                    False)

        # also two values
        input_qc_out = QuantumCircuit(4)
        input_qc_out.rz(phi=Parameter("x1"), qubit=0)
        input_qc_out.rz(phi=Parameter("x2"), qubit=1)
        input_qc_out.rz(phi=Parameter("x3"), qubit=2)
        input_qc_out.rz(phi=Parameter("x4"), qubit=3)
        self.out_set_qc: QuantumCircuit
        self.__out_sequential: nn.Module
        self.out_set_qc, self.__out_qnn = get_qc_and_torch_sequential(input_qc_out, True)
        self.out_enc = nn.Sequential(
            ResizeAfterCircuit(),
            nn.Linear(2, 1),
            nn.Sigmoid()
        )

    def forward(self, joins: torch.Tensor, predicates: torch.Tensor):
        joins = preprocessing_resize(joins)
        joins = self.__joins_qnn(joins)
        joins = mean_and_resize(joins)

        predicates = preprocessing_resize(predicates)
        predicates = self.__predicates_qnn(predicates)
        predicates = mean_and_resize(predicates)

        concat_tensor = torch.cat((joins, predicates), dim=-1)
        concat_tensor = preprocessing_resize(concat_tensor)
        out = self.__out_qnn(concat_tensor)
        return self.out_enc(out)
