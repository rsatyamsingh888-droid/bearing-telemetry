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
    args = parser.parse_args()


    train_bearings, val_bearings = fold_bearings(args.fold)
    train_ds = WindowDataset("dev", bearings=train_bearings)
    ds = WindowDataset("dev", bearings=val_bearings, norm=train_ds.norm)
    model = BearingCNN()
    suffix = "_aug" if args.augment else ""
    model.load_state_dict(torch.load(f"runs/cnn/fold{args.fold}{suffix}/best.pt"))
    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(ds.x[i:i + 256]).argmax(dim=1) for i in range(0, len(ds), 256)]).numpy()
    y = ds.y.numpy()

    n = len(CLASSES)
    matrix = np.bincount(y * n + pred, minlength=n * n).reshape(n, n)
    print(f"fold {args.fold}: accuracy {np.mean(pred == y):.3f}\n")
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