import argparse

import numpy as np
import torch

from bearingtel.dataset import CLASSES, WindowDataset
from bearingtel.folds import fold_bearings
from bearingtel.model import BearingCNN

STATES = ["healthy", "developing", "faulty"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=3)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()


    model = BearingCNN()
    if args.test:
        saved = np.load("runs/cnn/final/norm.npz")
        ds = WindowDataset("test", norm=(saved["mean"], saved["std"]))
        model.load_state_dict(torch.load("runs/cnn/final/model.pt"))
        label = "TEST"
    else:
        train_bearings, val_bearings = fold_bearings(args.fold)
        train_ds = WindowDataset("dev", bearings=train_bearings)
        ds = WindowDataset("dev", bearings=val_bearings, norm=train_ds.norm)
        suffix = "_aug" if args.augment else ""
        model.load_state_dict(torch.load(f"runs/cnn/fold{args.fold}{suffix}/best.pt"))
        label = f"fold {args.fold}"

    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(ds.x[i:i + 256]).argmax(dim=1) for i in range(0, len(ds), 256)]).numpy()
    y = ds.y.numpy()

    n = len(CLASSES)
    matrix = np.bincount(y * n + pred, minlength=n * n).reshape(n, n)
    print(f"{label}: accuracy {np.mean(pred == y):.3f}")
    damaged = y != 0
    print(f"damage detected: {np.mean(pred[damaged] != 0):.3f} of damaged windows")
    print(f"false alarms: {np.mean(pred[~damaged] != 0):.3f} of healthy windows")
    for state, name in [(1, "developing"), (2, "faulty")]:
        mask = ds.state == state
        print(f" {name:10s} damage detected {np.mean(pred[mask] != 0):.3f}, "
              f"correct fault type {np.mean(pred[mask] == y[mask]):.3f}")
    print()
        
    print("confusion matrix (row = true class, columns = predicted)")
    print(" " * 11 + "".join(f"{c[:7]:>8s}" for c in CLASSES))
    for i, name in enumerate(CLASSES):
        print(f"{name:11s}" + "".join(f"{v:8d}" for v in matrix[i]))

    print("\nper recording")
    for bearing in sorted(set(ds.bearing)):
        for state in range(3):
            mask = (ds.bearing == bearing) & (ds.state == state)
            if not mask.any():
                continue
            most = CLASSES[np.bincount(pred[mask], minlength=n).argmax()]
            print(f"bearing {bearing:2d} {STATES[state]:10s} true {CLASSES[y[mask][0]]:8s} "
                  f"correct {np.mean(pred[mask] == y[mask]):.2f} mostly predicted {most}")





if __name__ == "__main__":
    main()