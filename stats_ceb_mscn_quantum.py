import argparse
from datetime import datetime
from qnn_cardest_data.StatsQueryEncDataset import StatsQueryEncDataset
from qnn_cardest_models.QuantumMSCN import QuantumMSCN
from qnn_cardest_models.SupervisedLearningPyTorch import SupervisedLearningPyTorch

from qnn_cardest_utils.simulator_helper import get_cpu_sampler

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Start Training",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--reps-layers", type=int, help="REQUIRED repetitions layers", required=True)
    parser.add_argument("--reps-qnn", type=int, help="REQUIRED repetitions qnn", required=True)
    parser.add_argument("--lr", type=int, help="REQUIRED learning rate", required=True)
    parser.add_argument("--batch-size", type=int, default=64, help="REQUIRED batch-size")
    parser.add_argument("--encoding-mode", type=int,
                        default=StatsQueryEncDataset.MODE_BIT_STRING_NUMERIC_ENCODED,
                        help="REQUIRED encoding mode", required=True)
    args = parser.parse_args()
    config = vars(args)

    reps_layers = int(config['reps_layers'])
    reps_qnn = int(config['reps_qnn'])
    lr_input = int(config['lr'])
    batch_size = int(config['batch_size'])
    encoding_mode = int(config['encoding_mode'])
    caption = "mscn-inoutenc-qu-rl{}-rqnn{}-lr{}-b{}-encoding{}".format(reps_layers, reps_qnn,
                                                                        lr_input, batch_size, encoding_mode)

    lr_input = lr_input * -1
    lr = 10**lr_input

    sampler = get_cpu_sampler()

    model = QuantumMSCN(reps_layers=reps_layers, reps_qnn=reps_qnn, _sampler=sampler)
    dataset = StatsQueryEncDataset(encoding_mode=encoding_mode)

    wandb_log: bool = False
    now_date = datetime.now()
    wandb_tags = ["{}-{}".format(now_date.strftime("%y%m%d"), caption)]
    log_on_filesystem = False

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
        lr=lr
    )
    train.training()
