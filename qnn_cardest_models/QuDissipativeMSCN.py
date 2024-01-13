import torch
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.parametertable import ParameterView
from torch import nn

from qnn_cardest_models.QuConvMSCN import get_torch_connector
from qnn_cardest_models.QuantumMSCN import get_joins_qc, get_predicates_qc, get_output_qc, preprocessing_resize, \
    mean_and_resize


def get_copy_with_new_parameters(qnn_qc: QuantumCircuit, param_index: int):
    qnn_copy = qnn_qc.copy()
    return qnn_copy.assign_parameters([Parameter("θ[{}]".format(i)) for i in
                                       range(param_index, param_index + qnn_copy.num_parameters)])


def get_dissipative_qc(
        input_qc: QuantumCircuit,
        qnn_qc: QuantumCircuit,
        reps_layers_dissipative: int = 2
) -> tuple[QuantumCircuit, ParameterView, list[Parameter]]:
    if input_qc.num_qubits != qnn_qc.num_qubits:
        raise Exception("need the same nof qubits")

    num_qubits = input_qc.num_qubits

    param_index = 0
    num_params = qnn_qc.num_parameters

    list_parameters = []

    qc = QuantumCircuit(num_qubits * reps_layers_dissipative, num_qubits)
    qc.h([i for i in range(num_qubits * reps_layers_dissipative)])

    current_dissipative_layer = 1
    current_start_qubit = (current_dissipative_layer-1) * num_qubits

    list_index_first_layer = [i for i in range(current_start_qubit, current_start_qubit + num_qubits)]
    list_index_second_layer = [i for i in
                               range(current_start_qubit + num_qubits, current_start_qubit + (2 * num_qubits))]

    qc.compose(input_qc, list_index_first_layer, inplace=True)
    qc.barrier(list_index_first_layer)
    qc.compose(qnn_qc, list_index_first_layer, inplace=True)
    list_parameters += qnn_qc.parameters
    param_index += num_params

    while current_dissipative_layer < reps_layers_dissipative:
        current_start_qubit = (current_dissipative_layer-1) * num_qubits
        list_index_first_layer = [i for i in range(current_start_qubit, current_start_qubit + num_qubits)]
        list_index_second_layer = [i for i in
                                   range(current_start_qubit + num_qubits, current_start_qubit + (2 * num_qubits))]

        qc.barrier()

        print(list_index_second_layer)
        for i in range(len(list_index_first_layer)):
            qc.cx(list_index_first_layer[i], list_index_second_layer[i])

        qc.barrier()

        if current_dissipative_layer == 1   :
            qc.compose(input_qc, list_index_first_layer, inplace=True)
            qc.barrier(list_index_first_layer)

        qnn_qc_copy = get_copy_with_new_parameters(qnn_qc, param_index)
        qc.compose(qnn_qc_copy, list_index_first_layer, inplace=True)
        list_parameters += qnn_qc_copy.parameters
        param_index += num_params

        qnn_qc_copy = get_copy_with_new_parameters(qnn_qc, param_index)
        qc.compose(qnn_qc_copy, list_index_second_layer, inplace=True)
        list_parameters += qnn_qc_copy.parameters
        param_index += num_params

        qc.barrier()

        for i in range(len(list_index_first_layer)):
            qc.cx(list_index_first_layer[len(list_index_first_layer) - (i + 1)], list_index_second_layer[i])

        qc.barrier()

        qnn_qc_copy = get_copy_with_new_parameters(qnn_qc, param_index)
        qc.compose(qnn_qc_copy, list_index_second_layer, inplace=True)
        list_parameters += qnn_qc_copy.parameters
        param_index += num_params
        current_dissipative_layer += 1

    for i in range(len(list_index_second_layer)):
        qc.measure(list_index_second_layer[i], i)

    return qc, input_qc.parameters, list_parameters


class QuDissipativeMSCN(nn.Module):

    def __init__(self):
        super().__init__()
        input_joins, qnn_joins = get_joins_qc(reps_qnn=1, qnn_rotation_block="rx")
        self.joins_qc, input_params_joins, qnn_params_joins = get_dissipative_qc(input_joins, qnn_joins)
        self.joins_layer = get_torch_connector(self.joins_qc, False, input_params_joins,
                                               qnn_params_joins)

        input_predicates, qnn_predicates = get_predicates_qc(reps_qnn=1, qnn_rotation_block="rx")
        self.predicates_qc, pred_input_params, pred_qnn_params = get_dissipative_qc(input_predicates, qnn_predicates)
        self.predicates_layer = get_torch_connector(self.predicates_qc, False, pred_input_params,
                                                    pred_qnn_params)

        input_out_module, qnn_out_module = get_output_qc(reps_qnn=1, qnn_rotation_block="rx")
        self.out_qc, input_params_out_layer, qnn_params_out_layer = get_dissipative_qc(input_out_module, qnn_out_module)
        self.output_qnn = get_torch_connector(self.out_qc, True, input_params_out_layer,
                                              qnn_params_out_layer)
        self.output_encoding = nn.Sequential(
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
