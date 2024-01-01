from torch import nn


class QuFullCardEst(nn.Module):

    def __init__(self, reps_layers: int, reps_qnn: int, _sampler: Sampler, qnn_rotation_block: str | list[str] = "rx"):
        super().__init__()

    # Create a model that has 2 qubits for join set, 2 qubits for predicates set -> without measurement having the
    # Output QNN on 4 qubits

    # other model like the MSCN but more qubits -> 4 qubits joins and predicates -> 32 outputs concated
    # 8 qubits output layer -> rx, ry, rz, afterwards crz sca -> 4*8 = 32
    def forward(self):
        raise Exception("not implemented")