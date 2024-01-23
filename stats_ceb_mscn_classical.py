import argparse
from datetime import datetime
from qnn_cardest_data.StatsQueryEncDataset import StatsQueryEncDataset
from qnn_cardest_models.ClassicalMSCN import ClassicalMSCN
from qnn_cardest_models.SupervisedLearningPyTorch import SupervisedLearningPyTorch

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Start Training",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--hidden-neurons", type=int, help="REQUIRED nof hidden neurons in the hidden layers", required=True)
    parser.add_argument("--lr", type=int, help="REQUIRED learning rate", required=True)
    parser.add_argument("--dataset-split", type=str, default=None)
    args = parser.parse_args()
    config = vars(args)

    nof_hidden = int(config['hidden_neurons'])
    lr_input = int(config['lr'])
    dataset_split = config['dataset_split']
    encoding_mode = StatsQueryEncDataset.MODE_COMBINATION_NUMERIC_ENCODED
    model = ClassicalMSCN(nof_hidden_layers=nof_hidden, encoding_mode=encoding_mode)
    dataset = StatsQueryEncDataset(encoding_mode=encoding_mode)

    caption = "mscn-classical-hn{}-lr{}-".format(nof_hidden, lr_input, encoding_mode)
    batch_size = 64
    lr_input = lr_input * -1
    lr = 10**lr_input

    wandb_log: bool = True
    now_date = datetime.now()
    wandb_tags = ["{}-{}".format(now_date.strftime("%y%m%d"), caption), "classical-models-q-error"]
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
        lr=lr,
        folder_name_for_train_val_split=dataset_split
    )
    train.training()
