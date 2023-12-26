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
from quantum_cardest.data.datasets.SqlDataset import SqlDataset
from quantum_cardest.utils.EnvVariablesService import EnvVariablesService
from models.SupervisedTraining import save_dataset_idx_to_file, write_and_output_results


class SupervisedLearningPyTorch:

    def __init__(
            self,
            model: Module,
            dataset: SqlDataset,
            nof_max_epochs: int,
            batch_size: int = 64,
            caption_training_name: str = "amplitude_encoded",
            wandb_log: bool = True,
            wandb_tags: list[str] | None = None,
            log_results_filesystem: bool = True,
            seed_random_dataset_split: int | None = None,
            lr: float = 1e-6
    ):
        if seed_random_dataset_split is not None:
            torch.manual_seed(seed_random_dataset_split)
        train_length: int = int(0.8 * len(dataset))
        test_length: int = len(dataset) - train_length
        train_dataset: Subset
        test_dataset: Subset
        train_dataset, test_dataset = torch.utils.data.random_split(
            dataset,
            (train_length, test_length)
        )
        self.__float_type = torch.FloatTensor
        if torch.cuda.is_available():
            dev = "cuda:0"
            self.__float_type = torch.cuda.FloatTensor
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

        self.__results_folder_name: str = "{}_{}".format(caption_training_name, shortuuid.uuid().lower())
        main_path: str = os.path.join(get_root_path(), "results", "9_StatsDatasets")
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

    def training(self):
        loss_fn = MSELoss(reduction='mean')

        self.__model.train()

        for epoch_index in range(self.__nof_epochs + 1):
            running_loss = 0.
            nof_batches = 0
            progress_bar = tqdm(range(len(self.__train_dataloader)))
            start_time_epoch = time.time()
            data: Tuple
            for i, data in enumerate(self.__train_dataloader):
                # Zero your gradients for every batch!
                self._optimizer.zero_grad()
                if len(data) == 3:
                    list_idx: torch.Tensor
                    inputs: torch.Tensor
                    labels: torch.Tensor
                    # Every qnn_cardest_data instance is an input + label pair
                    list_idx, inputs, labels = data

                    list_idx.to(self.__device)
                    inputs.to(self.__device)
                    labels.to(self.__device)

                    inputs = inputs.type(self.__float_type)
                    labels = labels.type(self.__float_type)

                    # Make predictions for this batch
                    outputs = self.__model(inputs)
                elif len(data) == 4:
                    joins: torch.Tensor
                    predicates: torch.Tensor
                    labels: torch.Tensor

                    _, joins, predicates, labels = data

                    joins = joins.type(self.__float_type)
                    predicates = predicates.type(self.__float_type)
                    labels = labels.type(self.__float_type)
                    # Make predictions for this batch
                    outputs = self.__model(joins, predicates)
                else:
                    raise Exception("invalid qnn_cardest_data length")

                output_size = outputs.size()
                labels = labels.reshape(output_size)
                # Compute the loss and its gradients
                loss = loss_fn(outputs, labels)
                # Gather qnn_cardest_data and report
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
                for i, data in enumerate(self.__test_dataloader):
                    if len(data) == 3:
                        list_idx: torch.Tensor
                        inputs: torch.Tensor
                        labels: torch.Tensor
                        # Every qnn_cardest_data instance is an input + label pair
                        _, list_idx, inputs, labels = data

                        list_idx.to(self.__device)
                        inputs.to(self.__device)
                        labels.to(self.__device)

                        inputs = inputs.type(self.__float_type)
                        labels = labels.type(self.__float_type)

                        # Make predictions for this batch
                        outputs = self.__model(inputs)
                    elif len(data) == 4:
                        joins: torch.Tensor
                        predicates: torch.Tensor
                        labels: torch.Tensor

                        _, joins, predicates, labels = data

                        joins = joins.type(self.__float_type)
                        predicates = predicates.type(self.__float_type)
                        labels = labels.type(self.__float_type)
                        # Make predictions for this batch
                        outputs = self.__model(joins, predicates)
                    else:
                        raise Exception("invalid qnn_cardest_data length")
                    output_size = outputs.size()
                    labels = labels.reshape(output_size)
                    loss = loss_fn(outputs, labels)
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
