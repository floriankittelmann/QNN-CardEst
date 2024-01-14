import csv
import json
import os
import time
from typing import Tuple
import shortuuid
import torch
import wandb
from torch.nn import MSELoss, Module
from torch.utils.data import Subset, DataLoader
from tqdm import tqdm
from pkg_root_path import get_root_path
from qnn_cardest_data.SqlDataset import SqlDataset
from qnn_cardest_utils.EnvVariablesService import EnvVariablesService
from qnn_cardest_utils.eval_helper import get_train_val_dataset


def save_dataset_idx_to_file(log_results_filesystem: bool, paths_results_folder: str, train_dataloder: DataLoader,
                             test_dataloader: DataLoader):
    if log_results_filesystem:
        if not os.path.isdir(paths_results_folder):
            os.mkdir(paths_results_folder)

        train_idx_list: list[int] = []
        torch_train_idx: torch.Tensor
        for data in train_dataloder:
            torch_train_idx = data[0]
            for idx in torch_train_idx.detach().numpy().tolist():
                train_idx_list.append(idx)

        test_idx_list: list[int] = []
        torch_idx: torch.Tensor
        for data in test_dataloader:
            torch_idx = data[0]
            for idx in torch_idx.detach().numpy().tolist():
                test_idx_list.append(idx)

        json_object = json.dumps({
            "train_idx": train_idx_list,
            "val_idx": test_idx_list
        }, indent=4)

        results_file = os.path.join(paths_results_folder, "train_val_idx.json")
        with open(results_file, "w") as outfile:
            outfile.write(json_object)


def write_and_output_results(
        wandb_log: bool,
        write_to_filesystem: bool,
        path_results_folder: str,
        results_filename: str,
        current_epoch: int,
        train_cost: float,
        val_cost: float | None,
        train_q_error: float | None,
        val_q_error: float | None,
        time_needed: float
):
    val_cost_caption: float | str = val_cost if val_cost is not None else "NaN"

    print("Epoch {} -> train-cost: {} - val-cost: {} - Time needed: {}s".format(
        current_epoch,
        train_cost,
        val_cost_caption,
        time_needed
    ))
    log: dict[str, float | None] = {
        "epoch": current_epoch,
        "train-loss": train_cost,
        "val-loss": val_cost,
        "train-q-error": train_q_error,
        "val-q-error": val_q_error,
        "time-needed": time_needed
    }

    if wandb_log:
        wandb.log(log)

    if write_to_filesystem:
        if not os.path.isdir(path_results_folder):
            os.mkdir(path_results_folder)
        results_file = os.path.join(path_results_folder, results_filename)
        if not os.path.exists(results_file):
            with open(results_file, 'w', encoding='UTF8') as f:
                writer = csv.writer(f)
                writer.writerow(log.keys())
        with open(results_file, 'a+', encoding='UTF8') as f:
            writer = csv.writer(f)
            writer.writerow(log.values())


def resume_training(
    model: Module,
    dataset: SqlDataset,
    nof_max_epochs: int,
    folder_name_in_results: str,
    batch_size: int,
    wandb_run_id: str | None,
    log_results_filesystem_resume: bool
):
    model = SupervisedLearningPyTorch(
        model=model,
        dataset=dataset,
        caption_training_name="default",
        nof_max_epochs=nof_max_epochs,
        batch_size=batch_size,
        folder_name_for_train_val_split=os.path.join(get_root_path(), "results", folder_name_in_results),
        log_results_filesystem=log_results_filesystem_resume,
        wandb_log=False
    )
    model.resume_training(
        folder_name_in_results=folder_name_in_results,
        wandb_run_id=wandb_run_id
    )


class SupervisedLearningPyTorch:

    def __init__(
            self,
            model: Module,
            dataset: SqlDataset,
            nof_max_epochs: int,
            caption_training_name: str,
            batch_size: int = 64,
            wandb_log: bool = True,
            wandb_tags: list[str] | None = None,
            log_results_filesystem: bool = True,
            lr: float = 1e-6,
            folder_name_for_train_val_split: str | None = None
    ):
        if folder_name_for_train_val_split is None:
            train_length: int = int(0.8 * len(dataset))
            test_length: int = len(dataset) - train_length
            train_dataset: Subset
            test_dataset: Subset
            train_dataset, test_dataset = torch.utils.data.random_split(
                dataset,
                (train_length, test_length)
            )
        else:
            train_dataset, test_dataset = get_train_val_dataset(dataset, folder_name_for_train_val_split)

        self.__float_type: torch._TensorBase = torch.FloatTensor
        if torch.cuda.is_available():
            dev = "cuda:0"
            self.__float_type = torch.cuda.FloatTensor  # type: ignore
            print("Use CUDA for torch")
        else:
            dev = "cpu"
            print("Use CPU for torch")
            self.__float_type = torch.FloatTensor
        self.__device = torch.device(dev)
        self.__model = model
        self.__model.to(self.__device)
        self.__train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        self.__test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True)
        self.__nof_epochs = nof_max_epochs
        self.__start_epoch = 0

        self.__results_folder_name: str = "{}_{}".format(caption_training_name, shortuuid.uuid().lower())
        main_path: str = os.path.join(get_root_path(), "results")
        if not os.path.exists(main_path):
            os.mkdir(main_path)

        self._path_results_folder: str = os.path.join(main_path, self.__results_folder_name)
        self.__log_results_filesystem = log_results_filesystem

        save_dataset_idx_to_file(self.__log_results_filesystem, self._path_results_folder, self.__train_dataloader,
                                 self.__test_dataloader)

        self._optimizer = torch.optim.Adam(self.__model.parameters(), lr=lr, amsgrad=True)
        self.__wandb_log = wandb_log
        if self.__wandb_log:
            env = EnvVariablesService()
            wandb.login(key=env.get_wandb_token())
            wandb_settings = wandb.Settings(_disable_stats=True)
            run = wandb.init(
                project="MA_Cardest_QML",
                name=self.__results_folder_name,
                settings=wandb_settings,
                tags=wandb_tags,
                config={
                    "batch_size": batch_size,
                    "lr": lr,
                    "optimizer": "Adam",
                    "training_name": self.__results_folder_name
                })

    def resume_training(self, folder_name_in_results: str, wandb_run_id: str | None):
        self._path_results_folder = os.path.join(get_root_path(), "results", folder_name_in_results)
        self.__results_folder_name = folder_name_in_results
        filename = "current_epoch.pth"
        loaded_data = torch.load(os.path.join(self._path_results_folder, filename),
                                 map_location=torch.device(self.__device))
        self.__model.load_state_dict(loaded_data['model_state_dict'])
        self._optimizer.load_state_dict(loaded_data['optimizer_state_dict'])
        self.__start_epoch = loaded_data['epoch'] + 1
        if wandb_run_id is not None:
            self.__wandb_log = True
            env = EnvVariablesService()
            wandb.login(key=env.get_wandb_token())
            wandb_settings = wandb.Settings(_disable_stats=True)
            wandb.init(
                id=wandb_run_id,
                project="MA_Cardest_QML",
                resume="must",
                settings=wandb_settings
            )
        self.training()


    def save_state_dicts(self, epoch: int, loss: float, filename: str = "current_epoch.pth"):
        if self.__log_results_filesystem:
            if not os.path.exists(self._path_results_folder):
                os.mkdir(self._path_results_folder)
            if not filename.endswith(".pth"):
                raise Exception("filename should end with '.pth'")
            state_dict = {
                'epoch': epoch,
                'model_state_dict': self.__model.state_dict(),
                'optimizer_state_dict': self._optimizer.state_dict(),
                'loss': loss,
            }
            torch.save(state_dict, os.path.join(self._path_results_folder, filename))

    def forward(self, data: Tuple):
        joins: torch.Tensor
        predicates: torch.Tensor
        labels: torch.Tensor
        _, joins, predicates, labels = data
        joins = joins.type(self.__float_type)
        predicates = predicates.type(self.__float_type)
        labels = labels.type(self.__float_type)
        outputs = self.__model(joins, predicates)
        output_size = outputs.size()
        labels = labels.reshape(output_size)
        return outputs, labels

    def training(self):
        loss_fn = MSELoss(reduction='mean')

        self.__model.train()

        for epoch_index in range(self.__start_epoch, self.__nof_epochs + 1):
            running_loss = 0.
            nof_batches = 0
            progress_bar = tqdm(range(len(self.__train_dataloader)))
            start_time_epoch = time.time()
            data_samples: Tuple
            for i, data_samples in enumerate(self.__train_dataloader):
                # Zero your gradients for every batch!
                self._optimizer.zero_grad()
                y_pred, labels = self.forward(data_samples)
                loss = loss_fn(y_pred, labels)
                running_loss += loss.item()
                loss.backward()

                # Adjust learning weights
                self._optimizer.step()

                # progress_bar.update(1)
                nof_batches += 1
                progress_bar.update(1)
            mean_loss_train = running_loss / float(nof_batches)

            mean_loss_val = None
            if epoch_index % 100 == 0:
                self.save_state_dicts(epoch_index, mean_loss_train, "epoch{}.pth".format(epoch_index))
                running_loss = 0.
                nof_batches = 0
                for i, data_samples in enumerate(self.__test_dataloader):
                    y_pred, labels = self.forward(data_samples)
                    loss = loss_fn(y_pred, labels)
                    running_loss += loss.item()
                    nof_batches += 1
                mean_loss_val = running_loss / float(nof_batches)

            progress_bar.close()
            self.save_state_dicts(epoch_index, mean_loss_train)
            write_and_output_results(
                wandb_log=self.__wandb_log,
                write_to_filesystem=self.__log_results_filesystem,
                path_results_folder=self._path_results_folder,
                results_filename="training_results.csv",
                current_epoch=epoch_index,
                train_cost=mean_loss_train,
                val_cost=mean_loss_val,
                time_needed=time.time() - start_time_epoch,
                train_q_error=None,
                val_q_error=None
            )
