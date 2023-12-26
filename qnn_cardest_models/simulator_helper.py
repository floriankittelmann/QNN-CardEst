from qiskit import Aer  # type: ignore
from qiskit.primitives import BackendSampler, BackendEstimator  # type: ignore
from qiskit_aer.primitives import Sampler


def get_cpu_sampler() -> Sampler:
    print("Training with CPU Sampler")
    sampler = Sampler(
        backend_options={
            "method": "statevector",
            "device": "CPU",
            "runtime_parameter_bind_enable": True
        },
        run_options={
            'shots': 100
        }
    )
    return sampler


def get_gpu_sampler() -> BackendSampler:
    print("Training with GPU Sampler")
    simulator = Aer.get_backend("aer_simulator")
    device_caption = 'GPU'
    simulator.set_options(
        device=device_caption,
        blocking_enable=True,
        blocking_qubits=20,
        batched_shots_gpu=True
    )
    return BackendSampler(backend=simulator)
