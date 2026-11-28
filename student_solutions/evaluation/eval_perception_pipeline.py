"""Evaluate trained perception CNN and full CNN -> Symbolic Solver pipeline."""

import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score
import torch

from student_solutions.evaluation.metrics import (
    classification_metrics,
    evaluate_attributes,
    evaluate_rules,
    plot_confusion_matrix,
)
from student_solutions.models.perception import PerceptionNet
from student_solutions.models.symbolic_solver import solve_from_arrays, solve_problem
from student_solutions.utils.data_loader import _resize_batch, get_files
from student_solutions.utils.xml_parser import RULES, SIZES, TYPES, load_problem

ATTR_NAMES = {
    "type": TYPES[1:6],
    "size": [str(s) for s in SIZES],
    "color": [str(i) for i in range(10)],
}


def load_model(ckpt_path, device):
    """Load PerceptionNet weights and metadata from checkpoint."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = PerceptionNet(backbone=ckpt["backbone"], attrs=ckpt["attrs"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def _print_confusions(attr, cm, names):
    """Print top off-diagonal confusions for one attribute."""
    pairs = []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if i != j and cm[i, j] > 0:
                pairs.append((int(cm[i, j]), names[i], names[j]))
    pairs.sort(reverse=True)
    if not pairs:
        print(f"  {attr:<6}: 0 errors")
    else:
        top = ", ".join(f"{t}->{p} ({n})" for n, t, p in pairs[:6])
        print(f"  {attr:<6}: {sum(x[0] for x in pairs)} errors | top: {top}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate perception model and end-to-end symbolic pipeline.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default="data/test-1k")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--max-errors", type=int, default=10)
    parser.add_argument("--save-cm-dir", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_model(args.checkpoint, device)
    attrs = list(ckpt["attrs"])
    files = get_files(args.data_dir, ckpt["config"], args.split)
    print(f"=== Perception Evaluation ({ckpt['backbone']} | config={ckpt['config']} | split={args.split} | n={len(files)}) ===")

    y_true = {a: [] for a in attrs}
    y_pred = {a: [] for a in attrs}
    true_rules, pred_rules, true_ans, pred_ans, oracle_ans = [], [], [], [], []
    err_problems, perc_err_problems, perc_err_solved = [], 0, 0
    full_pipeline = set(attrs) == {"type", "size", "color"}

    for _, npz_path in files:
        prob = load_problem(npz_path, load_images=True)
        imgs = _resize_batch(prob["images"], ckpt["image_size"]).astype(np.float32) / 255.0
        with torch.no_grad():
            logits = model(torch.from_numpy(imgs).unsqueeze(1).to(device))
        preds = {a: logits[a].argmax(dim=1).cpu().numpy() for a in attrs}

        gt = {
            a: np.array([prob["panels"][p][0][a] - (1 if a == "type" else 0) for p in range(16)], dtype=np.int64)
            for a in attrs
        }
        for a in attrs:
            y_true[a].append(gt[a])
            y_pred[a].append(preds[a])

        if full_pipeline:
            arrs = {a: np.full((16, 2), -1, dtype=np.int64) for a in attrs}
            for a in attrs:
                arrs[a][:, 0] = preds[a]
            res = solve_from_arrays(arrs["type"], arrs["size"], arrs["color"], num_components=1, num_slots=1)
            oracle = solve_problem(prob["panels"])

            true_rules.append(prob["rules"])
            pred_rules.append(res["rules"])
            true_ans.append(prob["target"])
            pred_ans.append(res["answer"])
            oracle_ans.append(oracle["answer"])

            panel_errs = [
                f"p{p}:{a} {ATTR_NAMES[a][gt[a][p]]}->{ATTR_NAMES[a][preds[a][p]]}"
                for p in range(16) for a in attrs if gt[a][p] != preds[a][p]
            ]
            if panel_errs:
                perc_err_problems += 1
                if res["answer"] == prob["target"]:
                    perc_err_solved += 1
            if res["answer"] != prob["target"]:
                err_problems.append((npz_path.name, prob["target"], res["answer"], panel_errs, prob["rules"][0], res["rules"][0]))

    y_true = {a: np.concatenate(v) for a, v in y_true.items()}
    y_pred = {a: np.concatenate(v) for a, v in y_pred.items()}
    attr_summary = evaluate_attributes(y_true, y_pred)

    print("\n--- Attribute Perception Metrics ---")
    if args.save_cm_dir:
        Path(args.save_cm_dir).mkdir(parents=True, exist_ok=True)
    cms = {}
    for a in attrs:
        names = ATTR_NAMES[a]
        cm_res = classification_metrics(y_true[a], y_pred[a], labels=list(range(len(names))), names=names)
        cms[a] = cm_res["confusion_matrix"]
        print(f"  {a:<6}: Acc={attr_summary[a]['accuracy']*100:.2f}% | Macro-F1={attr_summary[a]['macro_f1']*100:.2f}%")
        print("    Per-class F1: " + ", ".join(f"{k}={v*100:.1f}%" for k, v in cm_res["per_class_f1"].items()))
        if args.save_cm_dir:
            fig = plot_confusion_matrix(cms[a], names, title=f"{ckpt['backbone']} - {a}", save_path=Path(args.save_cm_dir) / f"cm_{ckpt['backbone']}_{a}.png")
            plt.close(fig)

    print("\n--- Perception Confusion Summary ---")
    for a in attrs:
        _print_confusions(a, cms[a], ATTR_NAMES[a])

    if full_pipeline:
        r_metrics = evaluate_rules(true_rules, pred_rules)
        solve_acc = accuracy_score(true_ans, pred_ans)
        oracle_acc = accuracy_score(true_ans, oracle_ans)
        print("\n--- End-to-End Pipeline (Image -> CNN -> Symbolic Solver) ---")
        print(f"  Rule Acc        : {r_metrics['accuracy']*100:.2f}% (Oracle: 100.00%)")
        print(f"  Rule Macro-F1   : {r_metrics['macro_f1']*100:.2f}% (Oracle: 100.00%)")
        print(f"  Solve Acc (0..7): {solve_acc*100:.2f}% ({int(solve_acc*len(true_ans))}/{len(true_ans)}) | Oracle: {oracle_acc*100:.2f}% | Random: 12.50%")
        print("  Per-rule F1     :", ", ".join(f"{r}={r_metrics['per_class_f1'][r]*100:.2f}%" for r in RULES))
        for attr_name, stats in r_metrics["by_attribute"].items():
            print(f"    Rule {attr_name:<15}: Acc={stats['accuracy']*100:.2f}%, F1={stats['macro_f1']*100:.2f}%")

        print(f"\n--- Error Propagation Analysis ---")
        print(f"  Problems with >=1 perception error: {perc_err_problems}/{len(files)} (still solved correctly: {perc_err_solved}/{perc_err_problems})")
        print(f"  Total solved wrong: {len(err_problems)}/{len(files)}")
        for fname, tgt, prd, p_errs, t_r, p_r in err_problems[: args.max_errors]:
            print(f"  - {fname}: target={tgt}, pred={prd} | perc_errs={p_errs}")
            print(f"      true_rules={t_r} | pred_rules={p_r}")


if __name__ == "__main__":
    main()
