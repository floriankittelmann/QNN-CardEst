from qiskit_aer.primitives import Sampler
from torch import nn


class QuantumMSCNMoreQubits(nn.Module):

    def __init__(self, _sampler: Sampler):
        super().__init__()

        # other model like the MSCN but more qubits -> 4 qubits joins and predicates -> 32 outputs concated
        # 8 qubits output layer -> rx, ry, rz, afterwards crz sca -> 4*8 = 32
