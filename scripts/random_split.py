import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from bearingtel.dataset import WindowDataset
from bearingtel.folds import GROUPS
from bearingtel.model import BearingCNN
from train import run_epoch


EPOCHS = 9


def main():
    torch.manual_seed(0)
    bearings = [b for group in GROUPS for b in group]
    ds = WindowDataset("dev", bearings=bearings)

    order = np.random.default_rng(0).permutation(len(ds))
    n_val = len(ds) // 5
    val_idx, train_idx = order[:n_val], order[n_val:]
    print(f"random split: {len(train_idx)} train windows, {len(val_idx)} val windows, "
          f"same {len(bearings)} bearings in both")

    train_loader = DataLoader(Subset(ds, train_idx), batch_size=64, shuffle=True)
    val_loader = DataLoader(Subset(ds, val_idx), batch_size=256)

    model = BearingCNN()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = run_epoch(model, train_loader, loss_fn, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, loss_fn)
        print(f"epoch {epoch} train {train_acc:.3f} val {val_acc:.3f}")



if __name__ == "__main__":
    main()