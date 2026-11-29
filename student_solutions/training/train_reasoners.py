import argparse
import itertools
from pathlib import Path
import random
import time
import numpy as np
from sklearn.metrics import accuracy_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from student_solutions.evaluation.metrics import evaluate_rules
from student_solutions.models.decision_tree_reasoner import DecisionTreeReasoner
from student_solutions.models.transformer_reasoner import ATTRS, MASK_TOKEN, TransformerReasoner
from student_solutions.utils.data_loader import get_files
from student_solutions.utils.xml_parser import RULES, load_problem


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def problem_to_arrays(prob):
    out = []
    for attr in ATTRS:
        arr = np.full((16, 2), -1, dtype=np.int64)
        offset = 1 if attr == "type" else 0
        for p in range(16):
            arr[p, 0] = prob["panels"][p][0][attr] - offset
        out.append(arr)
    return tuple(out)


def eval_on_problems(reasoner, problems):
    true_rules, pred_rules, true_ans, pred_ans = [], [], [], []
    for prob in problems:
        t, s, c = problem_to_arrays(prob)
        res = reasoner.solve_from_arrays(t, s, c)
        true_rules.append(prob["rules"])
        pred_rules.append(res["rules"])
        true_ans.append(prob["target"])
        pred_ans.append(res["answer"])
    rule_acc = evaluate_rules(true_rules, pred_rules)["accuracy"]
    solve_acc = accuracy_score(true_ans, pred_ans)
    return rule_acc, solve_acc


def build_seq_tensors(problems, augment=False):
    seqs, attrs, rules, vals = [], [], [], []
    perms = list(itertools.permutations([0, 1, 2])) if augment else [(0, 1, 2)]

    for prob in problems:
        tgt = prob["target"]
        r_map = {a: r for r, a in prob["rules"][0]}
        for ai, attr in enumerate(ATTRS):
            off = 1 if attr == "type" else 0
            ctx = [prob["panels"][i][0][attr] - off for i in range(8)]
            ans_val = prob["panels"][8 + tgt][0][attr] - off
            grid = ctx + [ans_val]
            rows = [grid[0:3], grid[3:6], grid[6:9]]
            rule_idx = RULES.index(r_map[attr.capitalize()])

            for r0, r1, r2 in perms:
                seqs.append(rows[r0] + rows[r1] + rows[r2][:2] + [MASK_TOKEN])
                attrs.append(ai)
                rules.append(rule_idx)
                vals.append(rows[r2][2])

    return torch.tensor(seqs), torch.tensor(attrs), torch.tensor(rules), torch.tensor(vals)


def train_dt(mode, train_probs, val_probs, args, out_dir):
    t0 = time.time()
    reasoner = DecisionTreeReasoner(mode=mode, max_depth=args.max_depth, seed=args.seed)
    reasoner.fit(train_probs)
    r_acc, s_acc = eval_on_problems(reasoner, val_probs)
    save_path = out_dir / f"reasoner_dt_{mode}_{args.config}.pkl"
    reasoner.save(save_path)
    print(f"DT ({mode:<3}) | val_rule_acc={r_acc*100:6.2f}% | val_solve_acc={s_acc*100:6.2f}% | saved to {save_path} ({time.time()-t0:.2f}s)")
    if mode == "rel":
        print("\n--- Learned Rule Tree Preview (Size, max_depth=3) ---")
        print(reasoner.describe_rule_tree("size", max_depth=3))


def train_transformer(train_probs, val_probs, args, out_dir):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_tr, a_tr, r_tr, v_tr = build_seq_tensors(train_probs, augment=True)
    x_va, a_va, r_va, v_va = build_seq_tensors(val_probs, augment=False)
    x_va = x_va.to(device)
    a_va = a_va.to(device)
    r_va = r_va.to(device)
    v_va = v_va.to(device)

    tr_loader = DataLoader(TensorDataset(x_tr, a_tr, r_tr, v_tr), batch_size=args.batch_size, shuffle=True)

    model = TransformerReasoner().to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    ce = nn.CrossEntropyLoss()
    save_path = out_dir / f"reasoner_transformer_{args.config}.pt"
    print(f"Training Transformer ({n_params:,} params) | train_seqs={len(x_tr)} | val_seqs={len(x_va)} | device={device}")

    best_key = (-1.0, -1.0, -float("inf"))
    best_info = None

    for ep in range(1, args.epochs + 1):
        model.train()
        for xb, ab, rb, vb in tr_loader:
            xb, ab = xb.to(device), ab.to(device)
            rb, vb = rb.to(device), vb.to(device)
            opt.zero_grad(set_to_none=True)
            rl, vl = model(xb, ab)
            loss = ce(rl, rb) + ce(vl, vb)
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            rl, vl = model(x_va, a_va)
            val_loss = float((ce(rl, r_va) + ce(vl, v_va)).item())
            val_next_acc = float((vl.argmax(1) == v_va).float().mean().item())
        val_rule_acc, val_solve_acc = eval_on_problems(model, val_probs)

        key = (val_solve_acc, val_rule_acc, -val_loss)
        mark = ""
        if key > best_key:
            best_key = key
            mark = " *"
            best_info = (ep, val_loss, val_rule_acc, val_next_acc, val_solve_acc)
            metrics = {
                "loss": val_loss,
                "rule_acc": val_rule_acc,
                "next_acc": val_next_acc,
                "solve_acc": val_solve_acc,
            }
            torch.save(
                {
                    "hparams": model.hparams,
                    "config": args.config,
                    "epoch": ep,
                    "val_metrics": metrics,
                    "state_dict": model.state_dict(),
                },
                save_path,
            )

        if ep in (1, 10, 20, 40, 60, args.epochs) or mark:
            print(
                f"Ep {ep:02d}/{args.epochs:02d} | val_loss={val_loss:.4f} | "
                f"rule={val_rule_acc*100:5.2f}% | next={val_next_acc*100:5.2f}% | "
                f"solve={val_solve_acc*100:5.2f}%{mark}"
            )

    ep, v_loss, r_acc, n_acc, s_acc = best_info
    print(
        f"\nBest Transformer @ epoch {ep}: val_loss={v_loss:.4f}, "
        f"rule_acc={r_acc*100:.2f}%, next_acc={n_acc*100:.2f}%, solve_acc={s_acc*100:.2f}%"
    )
    print(f"Saved to: {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Train DT and Transformer reasoners on center_single.")
    parser.add_argument("--model", type=str, default="all", choices=["dt_raw", "dt_rel", "transformer", "all"])
    parser.add_argument("--data-dir", type=str, default="data/test-1k")
    parser.add_argument("--config", type=str, default="center_single")
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = Path("student_solutions/checkpoints")
    out_dir.mkdir(parents=True, exist_ok=True)
    train_probs = [load_problem(p, load_images=False) for _, p in get_files(args.data_dir, args.config, "train")]
    val_probs = [load_problem(p, load_images=False) for _, p in get_files(args.data_dir, args.config, "val")]

    if args.model in ("dt_raw", "all"):
        train_dt("raw", train_probs, val_probs, args, out_dir)
    if args.model in ("dt_rel", "all"):
        train_dt("rel", train_probs, val_probs, args, out_dir)
    if args.model in ("transformer", "all"):
        train_transformer(train_probs, val_probs, args, out_dir)


if __name__ == "__main__":
    main()
