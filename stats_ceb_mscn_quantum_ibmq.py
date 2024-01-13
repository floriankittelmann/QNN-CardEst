import argparse
from datetime import datetime
from qiskit_ibm_runtime import QiskitRuntimeService, Session, Sampler
from qnn_cardest_data.StatsQueryEncDataset import StatsQueryEncDataset
from qnn_cardest_models.QuantumMSCN import QuantumMSCN
from qnn_cardest_models.SupervisedLearningPyTorch import SupervisedLearningPyTorch
from qnn_cardest_utils.EnvVariablesService import EnvVariablesService
from qnn_cardest_utils.eval_helper import count_parameters_in_model

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Start Training on Quantum Computer",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--reps-layers", type=int, help="REQUIRED repetitions layers", required=True)
    parser.add_argument("--reps-qnn", type=int, help="REQUIRED repetitions qnn", required=True)
    parser.add_argument("--lr", type=int, help="REQUIRED learning rate", required=True)
    parser.add_argument("--batch-size", type=int, default=64, help="REQUIRED batch-size")
    parser.add_argument("--multiple-rot-blocks", action=argparse.BooleanOptionalAction)
    parser.add_argument("--dataset-split", type=str, default=None)
    parser.add_argument("--ibmq", type=str, help="REQUIRED Quantum Computer instance", required=True)
    args = parser.parse_args()
    config = vars(args)

    reps_layers = int(config['reps_layers'])
    reps_qnn = int(config['reps_qnn'])
    lr_input = int(config['lr'])
    batch_size = int(config['batch_size'])
    multiple_rot_blocks = bool(config['multiple_rot_blocks'])
    ibmq_instance = str(config['ibmq'])
    dataset_split = config['dataset_split']
    encoding_mode = StatsQueryEncDataset.MODE_COMBINATION_NUMERIC_ENCODED

    lr_input = lr_input * -1
    lr = 10 ** lr_input

    qnn_rotation_block = "rx"
    caption_r = "rx"
    if multiple_rot_blocks:
        qnn_rotation_block = ["rx", "ry"]
        caption_r = "rxry"

    caption = "mscn-quantum-rl{}-rqnn{}-lr{}-b{}_{}".format(reps_layers, reps_qnn,
                                                            lr_input, batch_size, caption_r)
    dataset = StatsQueryEncDataset(encoding_mode=encoding_mode)

    wandb_log: bool = True
    now_date = datetime.now()
    wandb_tags = ["{}-{}".format(now_date.strftime("%y%m%d"), caption), "compare-final-models"]
    log_on_filesystem = True

    envService = EnvVariablesService()
    service: QiskitRuntimeService = QiskitRuntimeService(
        channel="ibm_quantum",
        instance=envService.get_runtime_instance(),
        token=envService.get_runtime_token()
    )

    nof_epochs = 500
    with Session(service=service, backend=ibmq_instance) as session:
        sampler = Sampler()
        model = QuantumMSCN(reps_layers=reps_layers, reps_qnn=reps_qnn, _sampler=sampler,
                            qnn_rotation_block=qnn_rotation_block)
        print("Numbers of parameters in model: {}".format(count_parameters_in_model(model)))
        train = SupervisedLearningPyTorch(
            model=model,
            batch_size=batch_size,
            dataset=dataset,
            caption_training_name=caption,
            wandb_log=wandb_log,
            wandb_tags=wandb_tags,
            log_results_filesystem=log_on_filesystem,
            nof_max_epochs=nof_epochs,
            lr=lr,
            folder_name_for_train_val_split=dataset_split
        )
        train.training()
