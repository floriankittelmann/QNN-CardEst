from qiskit import QuantumCircuit
from torch import nn
from qnn_cardest_models.QuantumMSCN import get_joins_qc


class QuDissipativeMSCN(nn.Module):

    def __init__(self):
        super().__init__()

        start_param = 0
        input_joins, qnn_joins = get_joins_qc(reps_qnn=1, qnn_rotation_block="rx")

        joins_qc = QuantumCircuit(4, 2)
        joins_qc.h([0, 1, 2, 3])
        joins_qc.compose(input_joins, [0, 1], inplace=True)
        joins_qc.barrier([0, 1])
        joins_qc.compose(qnn_joins, [0, 1], inplace=True)

        joins_qc.barrier()

        joins_qc.cx(0, 2)
        joins_qc.cx(1, 3)

        joins_qc.barrier()

        joins_qc.compose(input_joins, [0, 1], inplace=True)
        joins_qc.barrier([0, 1])
        joins_qc.compose(qnn_joins.copy(), [0, 1], inplace=True)
        joins_qc.compose(qnn_joins.copy(), [2, 3], inplace=True)

        joins_qc.barrier()

        joins_qc.cx(0, 2)
        joins_qc.cx(1, 3)

        joins_qc.barrier()

        joins_qc.compose(qnn_joins.copy(), [2, 3], inplace=True)
        joins_qc.measure(2, 0)
        joins_qc.measure(3, 1)
        self.joins_qc = joins_qc

