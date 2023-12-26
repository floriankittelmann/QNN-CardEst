import json
import os
from pkg_root_path import get_root_path


class EnvVariablesService:
    def __init__(self):
        data = open(os.path.join(get_root_path(), 'env.json'), 'rb')
        self.__data = json.load(data)

    def get_runtime_instance(self) -> str:
        return self.__data["qiskit_runtime"]["instance"]

    def get_runtime_token(self) -> str:
        return self.__data["qiskit_runtime"]["token"]

    def get_wandb_token(self) -> str:
        return self.__data["wandb_token"]

    def get_wandb_project(self) -> str:
        return self.__data["wandb_project"]

    def is_local_laptop(self) -> bool:
        return self.__data["is_local_laptop"]
