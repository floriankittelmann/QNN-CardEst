import argparse
from datetime import datetime
from qnn_cardest_data.StatsQueryEncDataset import StatsQueryEncDataset
from qnn_cardest_models.QuantumMSCN import QuantumMSCN
from qnn_cardest_models.SupervisedLearningPyTorch import SupervisedLearningPyTorch
from qnn_cardest_utils.eval_helper import count_parameters_in_model

from qnn_cardest_utils.simulator_helper import get_cpu_sampler

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Start Training on Quantum Computer",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--reps-layers", type=int, help="REQUIRED repetitions layers", required=True)
    parser.add_argument("--reps-qnn", type=int, help="REQUIRED repetitions qnn", required=True)
    parser.add_argument("--lr", type=int, help="REQUIRED learning rate", required=True)
    parser.add_argument("--batch-size", type=int, default=64, help="REQUIRED batch-size")
    parser.add_argument("--multiple-rot-blocks", action=argparse.BooleanOptionalAction)
    parser.add_argument("--dataset-split", type=str, default=None)
    args = parser.parse_args()
    config = vars(args)

    reps_layers = int(config['reps_layers'])
    reps_qnn = int(config['reps_qnn'])
    lr_input = int(config['lr'])
    batch_size = int(config['batch_size'])
    multiple_rot_blocks = bool(config['multiple_rot_blocks'])
    dataset_split = config['dataset_split']
    encoding_mode = StatsQueryEncDataset.MODE_COMBINATION_NUMERIC_ENCODED

    lr_input = lr_input * -1
    lr = 10 ** lr_input

    sampler = get_cpu_sampler()

    qnn_rotation_block = "rx"
    caption_r = "rx"
    if multiple_rot_blocks:
        qnn_rotation_block = ["rx", "ry", "rz"]
        caption_r = "rxryrz"
    model = QuantumMSCN(reps_layers=reps_layers, reps_qnn=reps_qnn, _sampler=sampler,
                        qnn_rotation_block=qnn_rotation_block)
    caption = "mscn-quantum-rl{}-rqnn{}-lr{}-b{}_{}".format(reps_layers, reps_qnn,
                                                            lr_input, batch_size, caption_r)
    print("Numbers of parameters in model: {}".format(count_parameters_in_model(model)))
    dataset = StatsQueryEncDataset(encoding_mode=encoding_mode)

    wandb_log: bool = True
    now_date = datetime.now()
    wandb_tags = ["{}-{}".format(now_date.strftime("%y%m%d"), caption), "multiple-rot-blocks"]
    log_on_filesystem = True

    nof_epochs = 500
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
