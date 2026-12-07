import argparse
import random
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from student_solutions.models.perception import ALL_ATTRS, SCALAR_CLASSES, PerceptionNet
from student_solutions.utils.data_loader import RAVENPanelDataset
from student_solutions.utils.xml_parser import CONFIGURATIONS


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _compute_loss_and_hits(logits, batch, attrs, ce_loss, device):
    loss = torch.zeros((), device=device)
    correct = {a: 0 for a in attrs}
    counts = {a: 0 for a in attrs}
    num_comp = next(iter(logits.values())).size(1)

    for attr in attrs:
        if attr in SCALAR_CLASSES:
            target = batch[attr][..., :num_comp].reshape(-1, num_comp).to(device, non_blocking=True)
            logits_flat = logits[attr].reshape(-1, SCALAR_CLASSES[attr])
            target_flat = target.reshape(-1)
            valid = target_flat >= 0
            if valid.any():
                loss = loss + ce_loss(logits_flat, target_flat)
                preds = logits_flat.argmax(dim=1)
                correct[attr] += int(((preds == target_flat) & valid).sum().item())
                counts[attr] += int(valid.sum().item())
        elif attr == "position":
            pos_true = batch["position_mask"][..., :num_comp, :].reshape(-1, num_comp, 9).to(device, non_blocking=True)
            pos_valid = batch["pos_valid"][..., :num_comp, :].reshape(-1, num_comp, 9).to(device, non_blocking=True)
            bce = F.binary_cross_entropy_with_logits(logits[attr], pos_true, reduction="none")
            if pos_valid.any():
                loss = loss + (bce * pos_valid).sum() / pos_valid.sum().clamp_min(1.0)
            # Evaluate position accuracy only on 4/9-slot grids (1-slot panels are trivially occupied)
            multi_slot = (pos_valid.sum(dim=-1, keepdim=True) > 1.5) & (pos_valid > 0.5)
            preds = (logits[attr] > 0.0).float()
            correct[attr] += int(((preds == pos_true) & multi_slot).sum().item())
            counts[attr] += int(multi_slot.sum().item())
        elif attr == "uniform":
            uni_true = batch["uniform"][..., :num_comp, :].reshape(-1, num_comp, 3).to(device, non_blocking=True)
            valid = uni_true >= 0.0
            # Clamp -1 padding before BCE so masked entries never produce negative/NaN losses
            bce = F.binary_cross_entropy_with_logits(logits[attr], uni_true.clamp_min(0.0), reduction="none")
            if valid.any():
                loss = loss + (bce * valid.float()).sum() / valid.float().sum().clamp_min(1.0)
            preds = (logits[attr] > 0.0).float()
            correct[attr] += int(((preds == uni_true) & valid).sum().item())
            counts[attr] += int(valid.sum().item())
    return loss, correct, counts


def run_epoch(model, loader, attrs, ce_loss, device, optimizer=None, scaler=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    total_loss, total_panels = 0.0, 0
    correct = {a: 0 for a in attrs}
    counts = {a: 0 for a in attrs}
    use_amp = device.type == "cuda"

    with torch.set_grad_enabled(is_train):
        for batch in loader:
            imgs = batch["image"].reshape(-1, 1, batch["image"].size(-2), batch["image"].size(-1))
            imgs = imgs.to(device, non_blocking=True)
            if is_train:
                optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(imgs)
                loss, batch_correct, batch_counts = _compute_loss_and_hits(logits, batch, attrs, ce_loss, device)
            if is_train and loss.requires_grad:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            num_panels = imgs.size(0)
            total_loss += loss.item() * num_panels
            total_panels += num_panels
            for attr in attrs:
                correct[attr] += batch_correct[attr]
                counts[attr] += batch_counts[attr]

    avg_loss = total_loss / max(total_panels, 1)
    accs = {a: (correct[a] / counts[a] if counts[a] > 0 else None) for a in attrs}
    return avg_loss, accs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data/test-1k")
    parser.add_argument("--configs", nargs="+", default=["all"])
    parser.add_argument("--backbone", type=str, default="resnet18", choices=["cnn", "resnet18"])
    parser.add_argument("--attrs", nargs="+", default=list(ALL_ATTRS), choices=list(ALL_ATTRS))
    parser.add_argument("--pool-size", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--max-per-config", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--tag", type=str, default=None)
    parser.add_argument("--save-path", type=str, default=None)
    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("--epochs must be >= 1")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        if device.type == "cuda":
            torch.backends.cudnn.benchmark = False
    elif device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    pin = device.type == "cuda"
    configs = CONFIGURATIONS if args.configs == ["all"] else args.configs

    train_ds = RAVENPanelDataset(args.data_dir, configs=configs, split="train", image_size=args.image_size, max_per_config=args.max_per_config, by_problem=True)
    val_ds = RAVENPanelDataset(args.data_dir, configs=configs, split="val", image_size=args.image_size, max_per_config=args.max_per_config, by_problem=True)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=pin, worker_init_fn=_seed_worker, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin, worker_init_fn=_seed_worker)

    model = PerceptionNet(backbone=args.backbone, attrs=args.attrs, num_components=2, pool_size=args.pool_size).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    ce_loss = nn.CrossEntropyLoss(ignore_index=-1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    tag = args.tag or (configs[0] if len(configs) == 1 else "all")
    save_path = Path(args.save_path) if args.save_path else Path("student_solutions/checkpoints") / f"perception_{args.backbone}_{tag}.pt"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Training {args.backbone} ({n_params:,} params) | configs={len(configs)} | train={len(train_ds)*16} panels | val={len(val_ds)*16} panels | device={device}", flush=True)
    best_key = (-1.0, -float("inf"))
    best_summary = None
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_accs = run_epoch(model, train_loader, args.attrs, ce_loss, device, optimizer, scaler)
        val_loss, val_accs = run_epoch(model, val_loader, args.attrs, ce_loss, device)
        scheduler.step()

        active_accs = [v for v in val_accs.values() if v is not None]
        mean_val_acc = float(np.mean(active_accs)) if active_accs else 0.0
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": val_loss, "train_accs": tr_accs, "val_accs": val_accs})
        key = (mean_val_acc, -val_loss)
        mark = ""
        if key > best_key:
            best_key = key
            best_summary = (epoch, val_loss, mean_val_acc, val_accs)
            torch.save({
                "backbone": args.backbone,
                "attrs": list(args.attrs),
                "configs": list(configs),
                "num_components": 2,
                "pool_size": args.pool_size,
                "image_size": args.image_size,
                "epoch": epoch,
                "val_loss": val_loss,
                "val_metrics": {"mean_acc": mean_val_acc, **{k: v for k, v in val_accs.items() if v is not None}},
                "history": history,
                "state_dict": model.state_dict(),
            }, save_path)
            mark = " *"

        acc_str = " ".join(
            f"{a[:3]}={val_accs[a]*100:5.2f}%" if val_accs[a] is not None else f"{a[:3]}=  n/a"
            for a in args.attrs
        )
        print(f"Epoch {epoch:02d}/{args.epochs:02d} ({time.time()-t0:5.1f}s) | tr={tr_loss:.4f} val={val_loss:.4f} | {acc_str} | mean={mean_val_acc*100:5.2f}%{mark}", flush=True)

    if best_summary is not None:
        ep, v_loss, m_acc, _ = best_summary
        print(f"\nBest @ epoch {ep}: val_loss={v_loss:.4f}, mean={m_acc*100:.2f}% | saved to {save_path}", flush=True)


if __name__ == "__main__":
    main()
