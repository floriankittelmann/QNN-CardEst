import argparse
from datetime import datetime
from qnn_cardest_data.StatsQueryEncDataset import StatsQueryEncDataset
from qnn_cardest_models.ClassicalMSCN import ClassicalMSCN
from qnn_cardest_models.SupervisedLearningPyTorch import SupervisedLearningPyTorch

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Start Training",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--hidden-layers", type=int, help="REQUIRED hidden layers", required=True)
    parser.add_argument("--lr", type=int, help="REQUIRED learning rate", required=True)
    parser.add_argument("--encoding-mode", type=int,
                        default=StatsQueryEncDataset.MODE_BIT_STRING_NUMERIC_ENCODED,
                        help="REQUIRED encoding mode", required=True)
    args = parser.parse_args()
    config = vars(args)

    nof_hidden = int(config['hidden_layers'])
    lr_input = int(config['lr'])
    encoding_mode = int(config['encoding_mode'])
    model = ClassicalMSCN(nof_hidden_layers=nof_hidden, one_hot_encoded=False)
    dataset = StatsQueryEncDataset(encoding_mode=encoding_mode)

    caption = "mscn-classical-hl{}-lr{}-encoding{}".format(nof_hidden, lr_input, encoding_mode)
    batch_size = 64
    lr_input = lr_input * -1
    lr = 10**lr_input

    wandb_log: bool = True
    now_date = datetime.now()
    wandb_tags = ["{}-{}".format(now_date.strftime("%y%m%d"), caption)]
    log_on_filesystem = True

    nof_epochs = 3000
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
