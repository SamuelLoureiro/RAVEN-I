"""Compare Symbolic Solver, Decision Trees, and Transformer on GT vs CNN attributes."""

import argparse
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score
import torch

from student_solutions.evaluation.eval_perception_pipeline import load_model
from student_solutions.evaluation.metrics import evaluate_attributes, evaluate_rules
from student_solutions.models.decision_tree_reasoner import DecisionTreeReasoner
from student_solutions.models.symbolic_solver import solve_from_arrays
from student_solutions.models.transformer_reasoner import ATTRS, TransformerReasoner
from student_solutions.training.train_reasoners import problem_to_arrays
from student_solutions.utils.data_loader import get_files
from student_solutions.utils.xml_parser import RULES, load_problem


def load_transformer(ckpt_path, device):
    """Load trained TransformerReasoner checkpoint."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = TransformerReasoner(**ckpt["hparams"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def predict_perception(model, probs, device, noise_std=0.0, seed=42):
    """Run perception CNN over problem images (optionally corrupted with Gaussian noise)."""
    rng = np.random.default_rng(seed)
    out = []
    for prob in probs:
        imgs = prob["images"].astype(np.float32) / 255.0
        if noise_std > 0.0:
            imgs = np.clip(imgs + rng.normal(0.0, noise_std, imgs.shape).astype(np.float32), 0.0, 1.0)
        with torch.no_grad():
            logits = model(torch.from_numpy(imgs).unsqueeze(1).to(device))
        arrs = {a: np.full((16, 2), -1, dtype=np.int64) for a in ATTRS}
        for a in ATTRS:
            arrs[a][:, 0] = logits[a].argmax(dim=1).cpu().numpy()
        out.append((arrs["type"], arrs["size"], arrs["color"]))
    return out


def eval_regime(title, probs, arr_list, reasoners):
    """Evaluate all reasoners on one attribute regime and return per-model results."""
    print(f"\n=== {title} (n={len(probs)}) ===")
    print(f"{'Model':<16} {'Rule Acc':>9} {'Rule F1':>8} {'Type R':>8} {'Size R':>8} {'Color R':>8} {'Solve Acc':>10}")
    print("-" * 74)
    true_rules = [p["rules"] for p in probs]
    true_ans = [p["target"] for p in probs]
    summary = {}

    for name, fn in reasoners.items():
        pred_rules, pred_ans = [], []
        for (t, s, c) in arr_list:
            res = fn(t, s, c)
            pred_rules.append(res["rules"])
            pred_ans.append(res["answer"])
        rm = evaluate_rules(true_rules, pred_rules)
        s_acc = accuracy_score(true_ans, pred_ans)
        by_a = rm["by_attribute"]
        print(
            f"{name:<16} {rm['accuracy']*100:>8.2f}% {rm['macro_f1']*100:>7.2f}% "
            f"{by_a['Type']['accuracy']*100:>7.2f}% {by_a['Size']['accuracy']*100:>7.2f}% "
            f"{by_a['Color']['accuracy']*100:>7.2f}% {s_acc*100:>9.2f}%"
        )
        summary[name] = {"rule_metrics": rm, "solve_acc": s_acc, "pred_rules": pred_rules, "pred_ans": pred_ans}
    return summary


def print_error_analysis(probs, res_map):
    """Print per-rule F1 and error overlap between DT (rel) and Transformer."""
    print("\n--- Per-Rule F1 (Learned Models) ---")
    for name in ("DT (raw)", "DT (rel)", "Transformer"):
        f1s = res_map[name]["rule_metrics"]["per_class_f1"]
        print(f"  {name:<12}: " + ", ".join(f"{r}={f1s[r]*100:.2f}%" for r in RULES))

    dt_wrong = {i for i, p in enumerate(probs) if res_map["DT (rel)"]["pred_ans"][i] != p["target"]}
    tr_wrong = {i for i, p in enumerate(probs) if res_map["Transformer"]["pred_ans"][i] != p["target"]}
    both = sorted(dt_wrong & tr_wrong)
    only_dt = sorted(dt_wrong - tr_wrong)
    only_tr = sorted(tr_wrong - dt_wrong)
    print(f"\n--- Solve Error Overlap (DT (rel) vs Transformer) ---")
    print(f"  DT (rel) wrong: {len(dt_wrong)} | Transformer wrong: {len(tr_wrong)} | Both: {len(both)} | Only DT: {len(only_dt)} | Only TR: {len(only_tr)}")
    for label, idxs in [("Both", both), ("Only DT (rel)", only_dt), ("Only Transformer", only_tr)]:
        for idx in idxs[:4]:
            p = probs[idx]
            print(
                f"    [{label}] {Path(p['npz_path']).name}: target={p['target']} "
                f"(DT={res_map['DT (rel)']['pred_ans'][idx]}, TR={res_map['Transformer']['pred_ans'][idx]}) | "
                f"true_rules={p['rules'][0]}"
            )


def main():
    parser = argparse.ArgumentParser(description="Evaluate and compare reasoners on center_single.")
    parser.add_argument("--data-dir", type=str, default="data/test-1k")
    parser.add_argument("--config", type=str, default="center_single")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--perception-ckpt", type=str, default="student_solutions/checkpoints/perception_resnet18_center_single_type_size_color.pt")
    parser.add_argument("--noise-std", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = Path("student_solutions/checkpoints")
    dt_raw = DecisionTreeReasoner.load(ckpt_dir / f"reasoner_dt_raw_{args.config}.pkl")
    dt_rel = DecisionTreeReasoner.load(ckpt_dir / f"reasoner_dt_rel_{args.config}.pkl")
    transformer = load_transformer(ckpt_dir / f"reasoner_transformer_{args.config}.pt", device)
    perception, _ = load_model(args.perception_ckpt, device)

    probs = [load_problem(p, load_images=True) for _, p in get_files(args.data_dir, args.config, args.split)]
    gt_arrs = [problem_to_arrays(p) for p in probs]
    clean_arrs = predict_perception(perception, probs, device, noise_std=0.0, seed=args.seed)
    noisy_arrs = predict_perception(perception, probs, device, noise_std=args.noise_std, seed=args.seed)

    for tag, arrs in [("Clean ResNet-18", clean_arrs), (f"Noisy ResNet-18 (std={args.noise_std:.2f})", noisy_arrs)]:
        yt = {a: np.stack([x[i][:, 0] for x in gt_arrs]) for i, a in enumerate(ATTRS)}
        yp = {a: np.stack([x[i][:, 0] for x in arrs]) for i, a in enumerate(ATTRS)}
        m = evaluate_attributes(yt, yp)
        print(f"Perception [{tag}]: " + ", ".join(f"{a}={m[a]['accuracy']*100:.2f}%" for a in ATTRS))

    reasoners = {
        "Symbolic Solver": lambda t, s, c: solve_from_arrays(t, s, c, num_components=1, num_slots=1),
        "DT (raw)": dt_raw.solve_from_arrays,
        "DT (rel)": dt_rel.solve_from_arrays,
        "Transformer": transformer.solve_from_arrays,
    }
    gt_res = eval_regime("Regime 1: XML Ground Truth", probs, gt_arrs, reasoners)
    print_error_analysis(probs, gt_res)
    eval_regime("Regime 2: ResNet-18 Predicted (Clean)", probs, clean_arrs, reasoners)
    noisy_res = eval_regime(f"Regime 3: ResNet-18 Predicted (Gaussian Noise std={args.noise_std:.2f})", probs, noisy_arrs, reasoners)
    print_error_analysis(probs, noisy_res)

    print("\n--- Decision Tree (rel) Interpretability Preview ---")
    for attr in ("size", "type"):
        print(f"[{attr.capitalize()} Rule Tree, max_depth=3]\n{dt_rel.describe_rule_tree(attr, max_depth=3)}")


if __name__ == "__main__":
    main()
