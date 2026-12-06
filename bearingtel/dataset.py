from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

DATA = Path("data/processed")
CLASSES = ["healthy", "inner", "outer", "ball", "cage"]


class WindowDataset(Dataset):
    def __init__(self, split, bearings=None, norm=None):
        arrays = np.load(DATA / f"{split}.npz")
        if bearings is None:
            keep = np.ones(len(arrays["y"]), dtype=bool)
        else:
           keep = np.isin(arrays["bearing"], bearings)
        x = arrays["x"][keep]

        if norm is None:
            norm = (x.mean(axis=(0, 2), keepdims=True), x.std(axis=(0, 2), keepdims=True))
        self.norm = norm

        self.x = torch.from_numpy((x - norm[0]) / norm[1])
        self.y = torch.from_numpy(arrays["y"][keep]).long()
        self.bearing = arrays["bearing"][keep]
        self.state = arrays["state"][keep] 


    def __len__(self):
         return len(self.y)

    def __getitem__(self, index):
         return self.x[index], self.y[index]


if __name__ == "__main__":
    ds = WindowDataset("dev")
    x, y = ds[0]
    print("windows:", len(ds))
    print("x:", x.shape, x.dtype, f"mean {ds.x.mean():.3f} std {ds.x.std(dim=(0, 2))}")
    print("y:", y, CLASSES[y])        

