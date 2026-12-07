import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from bearingtel.dataset import WindowDataset
from bearingtel.folds import GROUPS
from bearingtel.model import BearingCNN
from train import run_epoch

OUT = Path("runs/cnn/final")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, required=True)
    args = parser.parse_args()

    torch.manual_seed(0)
    bearings = [b for group in GROUPS for b in group]
    ds = WindowDataset("dev", bearings=bearings)
    loader = DataLoader(ds, batch_size=64, shuffle=True)

    model = BearingCNN()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(1, args.epochs + 1):
        loss, acc = run_epoch(model, loader, loss_fn, optimizer)
        print(f"epoch {epoch:2d} train {loss:.3f} / {acc:.2f}")

    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), OUT / "model.pt")
    np.savez(OUT / "norm.npz", mean=ds.norm[0], std=ds.norm[1])
    print(f"trained on bearings {bearings}, saved to {OUT}")



if __name__ == "__main__":
    main()