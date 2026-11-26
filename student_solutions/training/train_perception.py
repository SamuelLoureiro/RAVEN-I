"""Train visual perception models (single or multi-head) on RAVEN-I panels."""

import argparse
from pathlib import Path
import random
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from student_solutions.models.perception import PerceptionNet
from student_solutions.utils.data_loader import RAVENPanelDataset


def set_seed(seed):
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, attrs, criterion, device, optimizer=None):
    """Run one training or validation epoch and return (avg_loss, acc_dict)."""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    total_loss, total_samples = 0.0, 0
    correct = {a: 0 for a in attrs}
    counts = {a: 0 for a in attrs}

    with torch.set_grad_enabled(is_train):
        for batch in loader:
            imgs = batch["image"].to(device, non_blocking=True)
            targets = {a: batch[a][:, 0].to(device, non_blocking=True) for a in attrs}

            if is_train:
                optimizer.zero_grad(set_to_none=True)
            logits = model(imgs)
            loss = sum(criterion(logits[a], targets[a]) for a in attrs)
            if is_train:
                loss.backward()
                optimizer.step()

            bs = imgs.size(0)
            total_loss += loss.item() * bs
            total_samples += bs
            for a in attrs:
                valid = targets[a] >= 0
                preds = logits[a].argmax(dim=1)
                correct[a] += ((preds == targets[a]) & valid).sum().item()
                counts[a] += valid.sum().item()

    avg_loss = total_loss / max(total_samples, 1)
    accs = {a: correct[a] / max(counts[a], 1) for a in attrs}
    return avg_loss, accs


def main():
    parser = argparse.ArgumentParser(description="Train RAVEN-I panel perception model.")
    parser.add_argument("--data-dir", type=str, default="data/test-1k")
    parser.add_argument("--config", type=str, default="center_single")
    parser.add_argument("--backbone", type=str, default="cnn", choices=["cnn", "resnet18"])
    parser.add_argument("--attrs", nargs="+", default=["type", "size", "color"], choices=["type", "size", "color"])
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--save-path", type=str, default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin = device.type == "cuda"

    train_ds = RAVENPanelDataset(args.data_dir, configs=args.config, split="train", image_size=args.image_size)
    val_ds = RAVENPanelDataset(args.data_dir, configs=args.config, split="val", image_size=args.image_size)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin)

    model = PerceptionNet(backbone=args.backbone, attrs=args.attrs).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    criterion = nn.CrossEntropyLoss(ignore_index=-1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    default_name = f"perception_{args.backbone}_{args.config}_{'_'.join(args.attrs)}.pt"
    save_path = Path(args.save_path) if args.save_path else Path("student_solutions/checkpoints") / default_name
    save_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Training {args.backbone} ({n_params:,} params) on {args.config} | attrs={args.attrs} | device={device}")
    best_key = (-1.0, -float("inf"))
    best_summary = None
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_accs = run_epoch(model, train_loader, args.attrs, criterion, device, optimizer)
        val_loss, val_accs = run_epoch(model, val_loader, args.attrs, criterion, device)
        scheduler.step()

        mean_val_acc = float(np.mean(list(val_accs.values())))
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": val_loss, "train_accs": tr_accs, "val_accs": val_accs})
        key = (mean_val_acc, -val_loss)
        saved_mark = ""
        if key > best_key:
            best_key = key
            best_summary = (epoch, val_loss, mean_val_acc, val_accs)
            torch.save({
                "backbone": args.backbone,
                "attrs": list(args.attrs),
                "config": args.config,
                "image_size": args.image_size,
                "epoch": epoch,
                "val_loss": val_loss,
                "val_metrics": {"mean_acc": mean_val_acc, **val_accs},
                "history": history,
                "state_dict": model.state_dict(),
            }, save_path)
            saved_mark = " *"

        acc_str = " ".join(f"{a}={val_accs[a]*100:5.2f}%" for a in args.attrs)
        print(f"Epoch {epoch:02d}/{args.epochs:02d} ({time.time()-t0:4.1f}s) | tr_loss={tr_loss:.4f} val_loss={val_loss:.4f} | {acc_str} | mean={mean_val_acc*100:5.2f}%{saved_mark}")

    ep, v_loss, m_acc, v_accs = best_summary
    acc_str = ", ".join(f"{a}={v_accs[a]*100:.2f}%" for a in args.attrs)
    print(f"\nBest checkpoint @ epoch {ep}: val_loss={v_loss:.4f}, mean_val_acc={m_acc*100:.2f}% ({acc_str})")
    print(f"Saved to: {save_path}")


if __name__ == "__main__":
    main()
