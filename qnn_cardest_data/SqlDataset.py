import abc
from typing import Any

import numpy as np
from torch.utils.data import Dataset


class SqlDataset(Dataset):

    @abc.abstractmethod
    def __len__(self) -> int:
        pass

    @abc.abstractmethod
    def __getitem__(self, idx: int) -> Any:
        pass
