import argparse
import json
import sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from student_solutions.evaluation.metrics import (
    classification_metrics,
    evaluate_attributes,
    evaluate_rules,
    has_perception_error,
    plot_confusion_matrix,
    position_metrics,
)
from student_solutions.models.perception import SCALAR_CLASSES, PerceptionNet
from student_solutions.models.transformer_reasoner import TransformerReasoner
from student_solutions.training.train_transformer import problem_to_arrays
from student_solutions.utils.data_loader import RAVENPanelDataset, get_files
from student_solutions.utils.xml_parser import CONFIG_SLOTS, CONFIGURATIONS, RULES, SIZES, TYPES, load_problem

ATTR_NAMES = {
    "type": TYPES[1:6],
    "size": [str(s) for s in SIZES],
    "color": [str(i) for i in range(10)],
    "number": [str(i + 1) for i in range(9)],
}


def load_perception(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    default_pool = 2 if ckpt["backbone"] == "cnn" else 1
    model = PerceptionNet(
        backbone=ckpt["backbone"],
        attrs=ckpt["attrs"],
        num_components=ckpt.get("num_components", 1),
        pool_size=ckpt.get("pool_size", default_pool),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def load_transformer(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = TransformerReasoner(**ckpt["hparams"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def _unpack_batch_preds(logits, attrs, batch_size, num_components):
    packed = {}
    for attr in attrs:
        y = logits[attr]
        if attr in SCALAR_CLASSES:
            arr = y.argmax(dim=-1).cpu().numpy().reshape(batch_size, 16, num_components)
            if num_components == 1:
                pad = np.full((batch_size, 16, 1), -1, dtype=np.int64)
                arr = np.concatenate([arr, pad], axis=2)
        else:
            arr = (y > 0.0).cpu().numpy().astype(np.float32).reshape(batch_size, 16, num_components, -1)
            if num_components == 1:
                pad = np.zeros((batch_size, 16, 1, arr.shape[-1]), dtype=np.float32)
                arr = np.concatenate([arr, pad], axis=2)
        packed[attr] = arr
    return packed


def predict_dataset(model, ckpt, data_dir, configs, split, device, batch_size=16, num_workers=4, noise_std=0.0, seed=42):
    ds = RAVENPanelDataset(data_dir, configs=configs, split=split, image_size=ckpt.get("image_size"), by_problem=True)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))
    attrs = list(ckpt["attrs"])
    num_components = ckpt.get("num_components", 1)
    rng = np.random.default_rng(seed)

    pred_out = {a: [] for a in attrs}
    gt_out = {k: [] for k in ("type", "size", "color", "number", "position_mask", "pos_valid", "uniform")}
    cfg_idxs = []

    with torch.no_grad():
        for batch in loader:
            imgs = batch["image"].reshape(-1, 1, batch["image"].size(-2), batch["image"].size(-1))
            if noise_std > 0.0:
                noise = torch.from_numpy(rng.normal(0.0, noise_std, imgs.shape).astype(np.float32))
                imgs = torch.clamp(imgs + noise, 0.0, 1.0)
            imgs = imgs.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(imgs)

            batch_preds = _unpack_batch_preds(logits, attrs, batch["image"].size(0), num_components)
            for attr in attrs:
                pred_out[attr].append(batch_preds[attr])
            for key in gt_out:
                gt_out[key].append(batch[key].numpy())
            cfg_idxs.append(batch["config_idx"].numpy())

    pred_cat = {a: np.concatenate(v, axis=0) for a, v in pred_out.items()}
    gt_cat = {k: np.concatenate(v, axis=0) for k, v in gt_out.items()}
    cfg_all = np.concatenate(cfg_idxs, axis=0)
    probs = [load_problem(p, load_images=False) for _, p in ds.samples]
    return probs, cfg_all, gt_cat, pred_cat


def _ci95(acc, n):
    return float(1.96 * np.sqrt(acc * (1.0 - acc) / max(n, 1)))


def _print_confusions(attr, cm, names):
    pairs = []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if i != j and cm[i, j] > 0:
                pairs.append((int(cm[i, j]), names[i], names[j]))
    pairs.sort(reverse=True)
    if not pairs:
        print(f"  {attr:<8}: 0 errors")
    else:
        top = ", ".join(f"{t}->{p} ({n})" for n, t, p in pairs[:5])
        print(f"  {attr:<8}: {sum(x[0] for x in pairs)} errors | top: {top}")


def plot_training_curves(history, title, save_path):
    if not history:
        return None
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    if "train_loss" in history[0]:
        axes[0].plot(epochs, [h["train_loss"] for h in history], label="train_loss", marker="o", markersize=3)
        axes[0].plot(epochs, [h["val_loss"] for h in history], label="val_loss", marker="s", markersize=3)
        axes[0].set_title(f"{title} - Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].legend()
        for attr in history[0].get("val_accs", {}):
            vals = [h["val_accs"].get(attr) for h in history]
            pts = [(e, v * 100.0) for e, v in zip(epochs, vals) if v is not None]
            if pts:
                axes[1].plot([p[0] for p in pts], [p[1] for p in pts], label=attr, marker="o", markersize=3)
        axes[1].set_title(f"{title} - Val Accuracy (%)")
        axes[1].set_xlabel("Epoch")
        axes[1].legend()
    else:
        axes[0].plot(epochs, [h["loss"] for h in history], label="val_loss", marker="o", markersize=3)
        axes[0].set_title(f"{title} - Val Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].legend()
        axes[1].plot(epochs, [h["rule_acc"] * 100.0 for h in history], label="rule_acc", marker="o", markersize=3)
        axes[1].plot(epochs, [h["solve_acc"] * 100.0 for h in history], label="solve_acc", marker="s", markersize=3)
        axes[1].set_title(f"{title} - Val Accuracy (%)")
        axes[1].set_xlabel("Epoch")
        axes[1].legend()
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def evaluate_perception(ckpt, probs, cfg_all, configs, gt, pred, save_cm_dir=None):
    attrs = list(ckpt["attrs"])
    scalar_attrs = [a for a in ("type", "size", "color", "number") if a in attrs]
    attr_sum = evaluate_attributes({a: gt[a] for a in scalar_attrs}, {a: pred[a] for a in scalar_attrs})

    print(f"=== Perception Evaluation ({ckpt['backbone']} | configs={len(configs)} | n={len(probs)}) ===")
    print("\n--- Overall Attribute Perception Metrics ---")
    cms = {}
    for attr in scalar_attrs:
        names = ATTR_NAMES[attr]
        valid = gt[attr].reshape(-1) >= 0
        if not valid.any():
            print(f"  {attr:<8}: n/a")
            continue
        cm_res = classification_metrics(gt[attr].reshape(-1)[valid], pred[attr].reshape(-1)[valid], labels=list(range(len(names))), names=names)
        cms[attr] = cm_res["confusion_matrix"]
        print(f"  {attr:<8}: Acc={attr_sum[attr]['accuracy']*100:6.2f}% | Macro-F1={attr_sum[attr]['macro_f1']*100:6.2f}%")
        if save_cm_dir:
            fig = plot_confusion_matrix(cms[attr], names, title=f"{ckpt['backbone']} - {attr}", save_path=Path(save_cm_dir) / f"cm_{ckpt['backbone']}_{attr}.png")
            plt.close(fig)

    pos_summary = None
    if "position" in attrs:
        slot_acc, slot_f1, exact_acc = position_metrics(gt["position_mask"], pred["position"], gt["pos_valid"])
        if slot_acc is not None:
            pos_summary = {"slot_acc": slot_acc, "slot_f1": slot_f1, "panel_exact": exact_acc}
            print(f"  position: SlotAcc={slot_acc*100:6.2f}% | SlotF1={slot_f1*100:6.2f}% | PanelExact={exact_acc*100:6.2f}% (multi-slot grids)")

    uni_acc = None
    if "uniform" in attrs:
        valid_u = gt["uniform"].reshape(-1) >= 0
        if valid_u.any():
            uni_acc = float((gt["uniform"].reshape(-1)[valid_u] == pred["uniform"].reshape(-1)[valid_u]).mean())
            print(f"  uniform : Acc={uni_acc*100:6.2f}%")

    print("\n--- Perception Confusion Summary ---")
    for attr in scalar_attrs:
        if attr in cms:
            _print_confusions(attr, cms[attr], ATTR_NAMES[attr])

    print("\n--- Per-Configuration Perception Breakdown ---")
    print(f"{'Configuration':<40} {'N':>5} {'AttrAcc':>8} {'PosEx':>7}")
    print("-" * 64)
    per_cfg = {}
    for cfg in configs:
        idxs = np.where(cfg_all == CONFIGURATIONS.index(cfg))[0]
        if len(idxs) == 0:
            continue
        sc_accs = []
        for attr in scalar_attrs:
            y_true, y_pred = gt[attr][idxs].reshape(-1), pred[attr][idxs].reshape(-1)
            valid = y_true >= 0
            if valid.any():
                sc_accs.append(float((y_true[valid] == y_pred[valid]).mean()))
        mean_sc = float(np.mean(sc_accs)) if sc_accs else 0.0
        _, _, pos_exact = position_metrics(gt["position_mask"][idxs], pred["position"][idxs], gt["pos_valid"][idxs]) if "position" in attrs else (None, None, None)
        pos_str = f"{pos_exact*100:6.2f}%" if pos_exact is not None else "    —  "
        print(f"{cfg:<40} {len(idxs):>5} {mean_sc*100:>7.2f}% {pos_str}")
        per_cfg[cfg] = {"n": int(len(idxs)), "attr_acc": mean_sc, "pos_exact": pos_exact}

    return {
        "backbone": ckpt["backbone"],
        "n_problems": len(probs),
        "attributes": attr_sum,
        "position": pos_summary,
        "uniform_acc": uni_acc,
        "per_config": per_cfg,
    }


def evaluate_transformer_regime(title, probs, cfg_all, configs, outs, save_cm_path=None):
    n = len(probs)
    true_rules = [p["rules"] for p in probs]
    true_ans = np.array([p["target"] for p in probs])
    pred_rules = [r["rules"] for r in outs]
    pred_ans = np.array([r["answer"] for r in outs])

    rule_metrics = evaluate_rules(true_rules, pred_rules)
    by_attr = rule_metrics["by_attribute"]
    solve_acc = float((pred_ans == true_ans).mean())
    ci = _ci95(solve_acc, n)

    print(f"\n=== {title} (n={n}) ===")
    print(f"{'Model':<13} {'RuleAcc':>8} {'RuleF1':>7} {'AttrDis':>8} {'Joint':>7} {'TypeR':>7} {'SizeR':>7} {'ColorR':>7} {'SolveAcc':>15}")
    print("-" * 88)
    print(
        f"{'Transformer':<13} {rule_metrics['accuracy']*100:>7.2f}% {rule_metrics['macro_f1']*100:>6.2f}% "
        f"{rule_metrics['attr_match_accuracy']*100:>7.2f}% {rule_metrics['joint_accuracy']*100:>6.2f}% "
        f"{by_attr.get('Type', {'accuracy': 0.0})['accuracy']*100:>6.2f}% "
        f"{by_attr.get('Size', {'accuracy': 0.0})['accuracy']*100:>6.2f}% "
        f"{by_attr.get('Color', {'accuracy': 0.0})['accuracy']*100:>6.2f}% "
        f"{solve_acc*100:>6.2f}% ±{ci*100:4.2f}%"
    )

    print("\n  Per-Rule F1:")
    print("    " + ", ".join(f"{r}={rule_metrics['per_class_f1'][r]*100:.2f}%" for r in RULES))

    print("\n  Per-Attribute Rule Accuracy & F1:")
    for attr_name, stats in by_attr.items():
        print(f"    {attr_name:<18} (n={stats['count']:>5}): Acc={stats['accuracy']*100:6.2f}%, F1={stats['macro_f1']*100:6.2f}%")

    print("\n  Rule Confusion Matrix (rows=True, cols=Pred):")
    print("    " + "  ".join(f"{r[:6]:>6}" for r in RULES))
    for r_name, row in zip(RULES, rule_metrics["confusion_matrix"]):
        print("    " + "  ".join(f"{int(val):>6d}" for val in row) + f"  | {r_name}")

    if save_cm_path is not None:
        fig = plot_confusion_matrix(rule_metrics["confusion_matrix"], RULES, title=title, save_path=save_cm_path)
        plt.close(fig)

    ok = pred_ans == true_ans
    per_cfg = {}
    print("\n  Per-Configuration Breakdown:")
    print(f"  {'Configuration':<40} {'N':>5} {'RuleAcc':>8} {'SolveAcc':>9}")
    print("  " + "-" * 66)
    for cfg in configs:
        idxs = np.where(cfg_all == CONFIGURATIONS.index(cfg))[0]
        if len(idxs) == 0:
            continue
        cfg_rm = evaluate_rules([true_rules[k] for k in idxs], [pred_rules[k] for k in idxs])
        cfg_solve = float(ok[idxs].mean())
        print(f"  {cfg:<40} {len(idxs):>5} {cfg_rm['accuracy']*100:>7.2f}% {cfg_solve*100:>8.2f}%")
        per_cfg[cfg] = {"n": int(len(idxs)), "rule_acc": cfg_rm["accuracy"], "joint_acc": cfg_rm["joint_accuracy"], "solve_acc": cfg_solve}

    return {"rm": rule_metrics, "solve_acc": solve_acc, "ci95": ci, "ok": ok, "per_config": per_cfg}


def _serialize_regime(summary):
    rm = summary["rm"]
    return {
        "solve_acc": summary["solve_acc"],
        "ci95": summary["ci95"],
        "rule_acc": rm["accuracy"],
        "rule_macro_f1": rm["macro_f1"],
        "attr_match_acc": rm["attr_match_accuracy"],
        "joint_acc": rm["joint_accuracy"],
        "per_rule_f1": rm["per_class_f1"],
        "by_attribute": rm["by_attribute"],
        "confusion_matrix": rm["confusion_matrix"].tolist(),
        "per_config": summary["per_config"],
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate PerceptionNet and TransformerReasoner on RAVEN-I.")
    parser.add_argument("--data-dir", type=str, default="data/test-1k")
    parser.add_argument("--configs", nargs="+", default=None)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--perception-ckpt", type=str, default=None)
    parser.add_argument("--reasoner-ckpt", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--noise-std", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-cm-dir", type=str, default=None)
    parser.add_argument("--save-json", type=str, default=None)
    args = parser.parse_args()

    if not args.perception_ckpt and not args.reasoner_ckpt:
        parser.error("Provide at least one of --perception-ckpt or --reasoner-ckpt.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.save_cm_dir:
        Path(args.save_cm_dir).mkdir(parents=True, exist_ok=True)

    perception, p_ckpt = load_perception(args.perception_ckpt, device) if args.perception_ckpt else (None, None)
    if args.configs == ["all"]:
        configs = CONFIGURATIONS
    elif args.configs is not None:
        configs = args.configs
    elif p_ckpt is not None:
        configs = p_ckpt.get("configs", [p_ckpt.get("config", "center_single")])
    else:
        configs = CONFIGURATIONS

    report = {
        "data_dir": args.data_dir,
        "split": args.split,
        "configs": list(configs),
        "noise_std": args.noise_std,
    }

    if perception is not None:
        probs, cfg_all, gt, pred = predict_dataset(
            perception, p_ckpt, args.data_dir, configs, args.split, device,
            batch_size=args.batch_size, noise_std=args.noise_std, seed=args.seed,
        )
        report["n_problems"] = len(probs)
        report["perception"] = evaluate_perception(p_ckpt, probs, cfg_all, configs, gt, pred, save_cm_dir=args.save_cm_dir)
        if args.save_cm_dir and p_ckpt.get("history"):
            plot_training_curves(p_ckpt["history"], f"Perception ({p_ckpt['backbone']})", Path(args.save_cm_dir) / "curves_perception.png")
    else:
        probs = [load_problem(p, load_images=False) for _, p in get_files(args.data_dir, configs, args.split)]
        cfg_all = np.array([CONFIGURATIONS.index(p["config"]) for p in probs], dtype=np.int64)
        gt, pred = None, None
        report["n_problems"] = len(probs)

    if args.reasoner_ckpt:
        transformer, t_ckpt = load_transformer(args.reasoner_ckpt, device)
        if args.save_cm_dir and t_ckpt.get("history"):
            plot_training_curves(t_ckpt["history"], "TransformerReasoner", Path(args.save_cm_dir) / "curves_transformer.png")

        gt_items = [problem_to_arrays(p) for p in probs]
        gt_outs = transformer.solve_batch(gt_items)
        cm_gt = Path(args.save_cm_dir) / "cm_rules_gt_transformer.png" if args.save_cm_dir else None
        gt_sum = evaluate_transformer_regime("Regime 1: XML Ground Truth -> Transformer", probs, cfg_all, configs, gt_outs, save_cm_path=cm_gt)
        report["regime1_gt"] = _serialize_regime(gt_sum)

        needs_np = any(max(CONFIG_SLOTS[c]) > 1 for c in configs)
        if p_ckpt is not None and needs_np and not {"number", "position"}.issubset(p_ckpt["attrs"]):
            print("\n[Warning] Skipping Regime 2: multi-slot configs require 'number' and 'position' heads in perception checkpoint.")
        elif p_ckpt is not None and {"type", "size", "color"}.issubset(p_ckpt["attrs"]):
            scalar_attrs = [a for a in ("type", "size", "color", "number") if a in p_ckpt["attrs"]]
            pred_items = []
            has_perc_err = np.zeros(len(probs), dtype=bool)
            for i, prob in enumerate(probs):
                slots = CONFIG_SLOTS[prob["config"]]
                pred_items.append((
                    pred["type"][i],
                    pred["size"][i],
                    pred["color"][i],
                    pred["number"][i] if "number" in pred else None,
                    pred["position"][i] if "position" in pred else None,
                    prob["num_components"],
                    slots,
                    pred["uniform"][i] if "uniform" in pred else None,
                ))
                has_perc_err[i] = has_perception_error(gt, pred, i, scalar_attrs=scalar_attrs)

            pred_outs = transformer.solve_batch(pred_items)
            cm_pred = Path(args.save_cm_dir) / "cm_rules_pred_transformer.png" if args.save_cm_dir else None
            pred_sum = evaluate_transformer_regime("Regime 2: Predicted Perception -> Transformer", probs, cfg_all, configs, pred_outs, save_cm_path=cm_pred)
            report["regime2_pred"] = _serialize_regime(pred_sum)

            n_err = int(has_perc_err.sum())
            n_clean = len(probs) - n_err
            drop = (pred_sum["solve_acc"] - gt_sum["solve_acc"]) * 100
            clean_acc = float(pred_sum["ok"][~has_perc_err].mean()) if n_clean else 0.0
            noisy_acc = float(pred_sum["ok"][has_perc_err].mean()) if n_err else 0.0
            report["error_propagation"] = {
                "clean_perc": n_clean,
                "noisy_perc": n_err,
                "drop_pp": drop,
                "clean_solve_acc": clean_acc,
                "noisy_solve_acc": noisy_acc,
            }
            print(f"\n=== Error Propagation Summary (clean_perc={n_clean}, noisy_perc={n_err}) ===")
            print(f"  Transformer : GT={gt_sum['solve_acc']*100:6.2f}% -> Pred={pred_sum['solve_acc']*100:6.2f}% (drop {drop:+5.2f} pp) | 0-err={clean_acc*100:6.2f}% | >=1-err={noisy_acc*100:6.2f}%")

    if args.save_json:
        json_path = Path(args.save_json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {json_path}")


if __name__ == "__main__":
    main()
