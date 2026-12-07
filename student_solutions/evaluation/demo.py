import argparse
import sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from student_solutions.evaluation.eval_pipeline import _unpack_batch_preds, load_perception, load_transformer, predict_dataset
from student_solutions.training.train_transformer import problem_to_arrays
from student_solutions.utils.xml_parser import CONFIG_SLOTS, CONFIGURATIONS, SIZES, TYPES, load_problem


def _fmt_panel(t, s, c, n, uni, num_comp, slots):
    parts = []
    for comp in range(num_comp):
        t_str = "MIXED" if (uni[comp, 0] <= 0.5 or t[comp] < 0) else TYPES[1 + int(t[comp])]
        s_str = "MIXED" if (uni[comp, 1] <= 0.5 or s[comp] < 0) else str(SIZES[int(s[comp])])
        c_str = "MIXED" if (uni[comp, 2] <= 0.5 or c[comp] < 0) else str(int(c[comp]))
        extra = f",n={int(n[comp])+1}" if slots[comp] > 1 else ""
        parts.append(f"c{comp}:({t_str},{s_str},col={c_str}{extra})")
    return " ".join(parts)


def _fmt_rules(rules):
    return " | ".join("[" + ", ".join(f"{r}({a})" for r, a in comp) + "]" for comp in rules)


def _save_example_plot(prob_img, gt_ans, pred_ans, pred_rules, scores, save_path):
    imgs = prob_img["images"]
    is_ok = pred_ans == gt_ans
    status = "CORRECT" if is_ok else "WRONG"
    color = "#1b7f3a" if is_ok else "#b42318"

    fig = plt.figure(figsize=(13.5, 5.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.35], wspace=0.15)
    gs_ctx = gs[0].subgridspec(3, 3, wspace=0.06, hspace=0.06)
    for i in range(9):
        r, c = divmod(i, 3)
        ax = fig.add_subplot(gs_ctx[r, c])
        if i < 8:
            ax.imshow(imgs[i], cmap="gray", vmin=0, vmax=255)
            ax.set_title(f"[{i}]", fontsize=8, pad=2)
        else:
            ax.text(0.5, 0.5, "?", fontsize=32, fontweight="bold", ha="center", va="center", color="#b42318")
            ax.set_facecolor("#f7f7f7")
        ax.set_xticks([])
        ax.set_yticks([])

    gs_cand = gs[1].subgridspec(2, 4, wspace=0.10, hspace=0.22)
    for k in range(8):
        r, c = divmod(k, 4)
        ax = fig.add_subplot(gs_cand[r, c])
        ax.imshow(imgs[8 + k], cmap="gray", vmin=0, vmax=255)
        tags = []
        edge, lw = "#cccccc", 1.0
        if k == gt_ans:
            tags.append("GT")
            edge, lw = "#1b7f3a", 2.8
        if k == pred_ans:
            tags.append("PRED")
            if k != gt_ans:
                edge, lw = "#b42318", 2.8
        lbl = f"Cand {k}" + (f" [{'/'.join(tags)}]" if tags else "") + f"\nsc={scores[k]:.2f}"
        ax.set_title(lbl, fontsize=8, color=edge if tags else "#222222", fontweight="bold" if tags else "normal", pad=3)
        for sp in ax.spines.values():
            sp.set_edgecolor(edge)
            sp.set_linewidth(lw)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        f"[{status}] {Path(prob_img['npz_path']).name} ({prob_img['config']}) | GT={gt_ans}, Pred={pred_ans}\n"
        f"GT rules  : {_fmt_rules(prob_img['rules'])}\n"
        f"Pred rules: {_fmt_rules(pred_rules)}",
        fontsize=9.5,
        color=color,
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.88])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def _print_case(idx, prob, gt_arrs, pred_arrs, out):
    slots = CONFIG_SLOTS[prob["config"]]
    nc = prob["num_components"]
    gt_t, gt_s, gt_c, gt_n, gt_uni = gt_arrs
    pr_t, pr_s, pr_c, pr_n, pr_uni = pred_arrs
    status = "CORRECT" if out["answer"] == prob["target"] else "WRONG"

    print(f"\n--- Example {idx}: {Path(prob['npz_path']).name} ({prob['config']}) [{status}] ---")
    print(f"  GT answer={prob['target']} | Pred answer={out['answer']} | Scores={np.round(out['scores'], 2).tolist()}")
    print(f"  GT rules  : {_fmt_rules(prob['rules'])}")
    print(f"  Pred rules: {_fmt_rules(out['rules'])}")
    for p_idx in (6, 7, 8 + prob["target"], 8 + out["answer"]):
        tag = f"Panel {p_idx}" if p_idx < 8 else f"Cand {p_idx - 8}"
        print(f"  {tag:<8} GT  : {_fmt_panel(gt_t[p_idx], gt_s[p_idx], gt_c[p_idx], gt_n[p_idx], gt_uni[p_idx], nc, slots)}")
        print(f"  {tag:<8} Pred: {_fmt_panel(pr_t[p_idx], pr_s[p_idx], pr_c[p_idx], pr_n[p_idx], pr_uni[p_idx], nc, slots)}")


def _pick_diverse(indices, probs, limit):
    chosen, seen_cfgs = [], set()
    for idx in indices:
        cfg = probs[idx]["config"]
        if cfg not in seen_cfgs:
            chosen.append(idx)
            seen_cfgs.add(cfg)
            if len(chosen) >= limit:
                return chosen
    for idx in indices:
        if idx not in chosen:
            chosen.append(idx)
            if len(chosen) >= limit:
                return chosen
    return chosen


def main():
    parser = argparse.ArgumentParser(description="Visual demo of PerceptionNet + TransformerReasoner.")
    parser.add_argument("--data-dir", type=str, default="data/test-1k")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--configs", nargs="+", default=["all"])
    parser.add_argument("--perception-ckpt", type=str, required=True)
    parser.add_argument("--reasoner-ckpt", type=str, required=True)
    parser.add_argument("--problem-npz", type=str, default=None)
    parser.add_argument("--num-correct", type=int, default=2)
    parser.add_argument("--num-errors", type=int, default=2)
    parser.add_argument("--save-dir", type=str, default="results/demo")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    perception, p_ckpt = load_perception(args.perception_ckpt, device)
    transformer, _ = load_transformer(args.reasoner_ckpt, device)
    save_dir = Path(args.save_dir)

    if args.problem_npz:
        prob = load_problem(args.problem_npz, load_images=True)
        imgs = torch.from_numpy(prob["images"].astype(np.float32) / 255.0).unsqueeze(1).to(device)
        with torch.no_grad():
            logits = perception(imgs)
        pred = _unpack_batch_preds(logits, list(p_ckpt["attrs"]), 1, p_ckpt.get("num_components", 1))
        slots = CONFIG_SLOTS[prob["config"]]
        gt_t, gt_s, gt_c, gt_n, gt_pos, _, _, gt_uni = problem_to_arrays(prob)
        pr_n = pred["number"][0] if "number" in pred else gt_n
        pr_pos = pred["position"][0] if "position" in pred else gt_pos
        pr_uni = pred["uniform"][0] if "uniform" in pred else gt_uni
        out = transformer.solve_from_arrays(
            pred["type"][0], pred["size"][0], pred["color"][0], pr_n, pr_pos, prob["num_components"], slots, pr_uni, device=device,
        )
        _print_case(1, prob, (gt_t, gt_s, gt_c, gt_n, gt_uni), (pred["type"][0], pred["size"][0], pred["color"][0], pr_n, pr_uni), out)
        out_path = save_dir / f"demo_{Path(prob['npz_path']).stem}.png"
        _save_example_plot(prob, prob["target"], out["answer"], out["rules"], out["scores"], out_path)
        print(f"Saved visual demo to {out_path}")
        return

    configs = CONFIGURATIONS if args.configs == ["all"] else args.configs
    probs, _, gt, pred = predict_dataset(perception, p_ckpt, args.data_dir, configs, args.split, device)
    pred_items = []
    for i, prob in enumerate(probs):
        slots = CONFIG_SLOTS[prob["config"]]
        pred_items.append((
            pred["type"][i], pred["size"][i], pred["color"][i],
            pred["number"][i] if "number" in pred else None,
            pred["position"][i] if "position" in pred else None,
            prob["num_components"], slots,
            pred["uniform"][i] if "uniform" in pred else None,
        ))
    outs = transformer.solve_batch(pred_items, device=device)

    correct_idxs = [i for i, (p, o) in enumerate(zip(probs, outs)) if o["answer"] == p["target"]]
    error_idxs = [i for i, (p, o) in enumerate(zip(probs, outs)) if o["answer"] != p["target"]]
    selected = _pick_diverse(correct_idxs, probs, args.num_correct) + _pick_diverse(error_idxs, probs, args.num_errors)

    for idx_num, i in enumerate(selected, start=1):
        prob_img = load_problem(probs[i]["npz_path"], load_images=True)
        gt_t, gt_s, gt_c, gt_n, _, _, _, gt_uni = problem_to_arrays(prob_img)
        pr_arrs = (
            pred["type"][i], pred["size"][i], pred["color"][i],
            pred["number"][i] if "number" in pred else gt_n,
            pred["uniform"][i] if "uniform" in pred else gt_uni,
        )
        _print_case(idx_num, prob_img, (gt_t, gt_s, gt_c, gt_n, gt_uni), pr_arrs, outs[i])
        status = "correct" if outs[i]["answer"] == prob_img["target"] else "error"
        out_path = save_dir / f"demo_{idx_num}_{status}_{prob_img['config']}.png"
        _save_example_plot(prob_img, prob_img["target"], outs[i]["answer"], outs[i]["rules"], outs[i]["scores"], out_path)
        print(f"  Saved plot -> {out_path}")


if __name__ == "__main__":
    main()
