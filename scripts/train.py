import argparse
import csv
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from bearingtel.dataset import WindowDataset

from bearingtel.dataset import WindowDataset
from bearingtel.folds import fold_bearings
from bearingtel.model import BearingCNN

RUNS = Path("runs/cnn")


def run_epoch(model, loader, loss_fn, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            logits = model(x)
            loss = loss_fn(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(dim=1) == y).sum().item()
            count += len(y)
    return total_loss / count, correct / count



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--fold", type=int, default=3)
    parser.add_argument("--augment", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(0)
    run_dir = RUNS / (f"fold{args.fold}" + ("_aug" if args.augment else ""))
    run_dir.mkdir(parents=True, exist_ok=True)

    train_bearings, val_bearings = fold_bearings(args.fold)
    train_ds = WindowDataset("dev", bearings=train_bearings, augment=args.augment)
    val_ds = WindowDataset("dev", bearings=val_bearings, norm=train_ds.norm)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=256)


    model = BearingCNN()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best = 0.0
    with open(run_dir / "log.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "seconds"])
        for epoch in range(1, args.epochs +1):
            start = time.time()
            train_loss, train_acc = run_epoch(model, train_loader, loss_fn, optimizer)
            val_loss, val_acc = run_epoch(model, val_loader, loss_fn)
            seconds = time.time() - start

            writer.writerow([epoch, f"{train_loss:.4f}", f"{train_acc:.4f}", f"{val_loss:.4f}", f"{val_acc:.4f}", f"{seconds:.1f}"])
            f.flush()

            note = ""
            if val_acc > best:
                best = val_acc
                torch.save(model.state_dict(), run_dir / "best.pt")
                note = "  (saved)"
            print(f"epoch {epoch:2d} train {train_loss:.3f} / {train_acc:.2f} "
                  f"val {val_loss:.3f} / {val_acc:.2f} {seconds:.1f}s{note}")
            print(f"fold {args.fold} augment={args.augment}: val bearings {val_bearings} best val accuracy {best:.3f}")



if __name__ == "__main__":
    main()


    
