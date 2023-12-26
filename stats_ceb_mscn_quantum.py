import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from quantum_cardest.data.datasets.StatsQueryEncDataset import StatsQueryEncDataset
from quantum_cardest.torch_models.QuantumCardPerceptron import QuantumCardPerceptron
from models.SupervisedLearningTorch import SupervisedLearningTorch
from qiskit_aer.primitives import Sampler

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Start Training",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--reps-layers", type=int, help="REQUIRED repetitions layers", required=True)
    parser.add_argument("--reps-qnn", type=int, help="REQUIRED repetitions qnn", required=True)
    parser.add_argument("--lr", type=int, help="REQUIRED learning rate", required=True)
    parser.add_argument("--batch-size", type=int, default=64, help="REQUIRED batch-size")
    args = parser.parse_args()
    config = vars(args)

    reps_layers = int(config['reps_layers'])
    reps_qnn = int(config['reps_qnn'])
    lr_input = int(config['lr'])
    batch_size = int(config['batch_size'])
    caption = "mscn-qu-rl{}-rqnn{}-lr{}-b{}".format(reps_layers, reps_qnn, lr_input, batch_size)

    lr_input = lr_input * -1
    lr = 10**lr_input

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

    model = QuantumCardPerceptron(reps_layers=reps_layers, reps_qnn=reps_qnn, _sampler=sampler)
    dataset = StatsQueryEncDataset(one_hot_encoded=False)

    wandb_log: bool = True
    now_date = datetime.now()
    wandb_tags = ["{}-{}".format(now_date.strftime("%y%m%d"), caption)]
    log_on_filesystem = True

    nof_epochs = 500
    train = SupervisedLearningTorch(
        model=model,
        batch_size=batch_size,
        dataset=dataset,
        caption_training_name=caption,
        wandb_log=wandb_log,
        wandb_tags=wandb_tags,
        log_results_filesystem=log_on_filesystem,
        nof_max_epochs=nof_epochs,
        lr=lr
    )
    train.training()
