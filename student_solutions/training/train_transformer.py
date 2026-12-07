import argparse
import itertools
import random
import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from student_solutions.evaluation.metrics import evaluate_rules
from student_solutions.models.transformer_reasoner import (
    ATTRS,
    MASK_TOKEN,
    MIXED_TOKEN,
    NP_CLASSES,
    NUM_POS_RULE_COUNT,
    TransformerReasoner,
)
from student_solutions.utils.data_loader import _pack_problem_panels, get_files
from student_solutions.utils.xml_parser import CONFIG_SLOTS, CONFIGURATIONS, RULES, load_problem

# RAVEN rules are independent per row, so permuting the 3 rows preserves rules and answers
PERM_LIST = [list(r0) + list(r1) + list(r2) for r0, r1, r2 in itertools.permutations([(0, 1, 2), (3, 4, 5), (6, 7, 8)])]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def problem_to_arrays(prob):
    t, s, c, n, pos, _, uni = _pack_problem_panels(prob["panels"])
    return t, s, c, n, pos, prob["num_components"], CONFIG_SLOTS[prob["config"]], uni


def eval_on_problems(model, problems):
    true_rules = [p["rules"] for p in problems]
    true_ans = [p["target"] for p in problems]
    items = [problem_to_arrays(p) for p in problems]
    outs = model.solve_batch(items)
    pred_rules = [o["rules"] for o in outs]
    pred_ans = [o["answer"] for o in outs]
    return evaluate_rules(true_rules, pred_rules)["accuracy"], accuracy_score(true_ans, pred_ans)


def build_grid_tensors(problems):
    scalar_grids, scalar_attrs, scalar_rules = [], [], []
    np_nums, np_masks, np_grid_ids, np_slots, np_rules = [], [], [], [], []

    for prob in problems:
        t, s, c, n, pos, n_comp, slots, _ = problem_to_arrays(prob)
        idx_list = list(range(8)) + [8 + prob["target"]]
        for comp_i in range(n_comp):
            rule_map = {a: r for r, a in prob["rules"][comp_i]}
            for attr_idx, attr_arr in enumerate((t, s, c)):
                grid = [int(attr_arr[p, comp_i]) if attr_arr[p, comp_i] >= 0 else MIXED_TOKEN for p in idx_list]
                scalar_grids.append(grid)
                scalar_attrs.append(attr_idx)
                scalar_rules.append(RULES.index(rule_map[ATTRS[attr_idx].capitalize()]))

            num_slots = slots[comp_i]
            if num_slots > 1:
                np_rule, np_attr = next(
                    (r, a) for r, a in prob["rules"][comp_i] if a in ("Number/Position", "Number", "Position")
                )
                np_nums.append([int(n[p, comp_i]) for p in idx_list])
                np_masks.append(pos[idx_list, comp_i, :])
                np_grid_ids.append(0 if num_slots <= 4 else 1)
                np_slots.append(num_slots)
                np_rules.append(NP_CLASSES.index((np_rule, np_attr)))

    scalar_ds = TensorDataset(torch.tensor(scalar_grids), torch.tensor(scalar_attrs), torch.tensor(scalar_rules))
    np_ds = None
    if np_nums:
        np_ds = TensorDataset(
            torch.tensor(np_nums),
            torch.tensor(np.stack(np_masks)),
            torch.tensor(np_grid_ids),
            torch.tensor(np_slots),
            torch.tensor(np_rules),
        )
    return scalar_ds, np_ds


def _mask_grids(grids, perm_table, masks=None, rand_perm=True):
    batch_size = grids.size(0)
    if rand_perm:
        perm = perm_table[torch.randint(0, 6, (batch_size,), device=grids.device)]
        perm_grids = grids.gather(1, perm)
    else:
        perm_grids = grids.clone()
    target_val = perm_grids[:, 8].clone()
    perm_grids[:, 8] = MASK_TOKEN
    if masks is None:
        return perm_grids, target_val
    if rand_perm:
        perm_masks = masks.gather(1, perm.unsqueeze(-1).expand(-1, -1, 9))
    else:
        perm_masks = masks.clone()
    target_mask = perm_masks[:, 8].clone()
    perm_masks[:, 8, :] = 0.0
    return perm_grids, target_val, perm_masks, target_mask


def train_transformer(train_probs, val_probs, args, save_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scalar_tr, np_tr = build_grid_tensors(train_probs)
    scalar_va, np_va = build_grid_tensors(val_probs)
    scalar_loader = DataLoader(scalar_tr, batch_size=args.batch_size, shuffle=True)
    np_loader = DataLoader(np_tr, batch_size=max(64, args.batch_size // 4), shuffle=True) if np_tr is not None else None

    perm_table = torch.tensor(PERM_LIST, dtype=torch.long, device=device)
    model = TransformerReasoner().to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    ce_loss = nn.CrossEntropyLoss()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    np_len = len(np_tr) if np_tr is not None else 0
    print(f"Training Transformer ({n_params:,} params) | sc={len(scalar_tr)} | np={np_len} | device={device}", flush=True)

    best_key = (-1.0, -1.0, -float("inf"))
    best_info = None
    history = []
    slot_idx = torch.arange(9, device=device).unsqueeze(0)

    for epoch in range(1, args.epochs + 1):
        model.train()
        np_iter = itertools.cycle(np_loader) if np_loader is not None else None
        for scalar_grid, attr_id, rule_id in scalar_loader:
            scalar_grid, attr_id, rule_id = scalar_grid.to(device), attr_id.to(device), rule_id.to(device)
            masked_seq, target_val = _mask_grids(scalar_grid, perm_table, rand_perm=True)

            optimizer.zero_grad(set_to_none=True)
            rule_logits, val_logits = model.forward_scalar(masked_seq, attr_id)
            loss = ce_loss(rule_logits, rule_id) + ce_loss(val_logits, target_val)

            if np_iter is not None:
                num_grid, mask_grid, grid_id, num_slots, np_rule = next(np_iter)
                num_grid, mask_grid = num_grid.to(device), mask_grid.to(device)
                grid_id, num_slots, np_rule = grid_id.to(device), num_slots.to(device), np_rule.to(device)
                np_in, np_target, mask_in, mask_target = _mask_grids(num_grid, perm_table, mask_grid, rand_perm=True)
                np_rule_logits, np_val_logits, np_pos_logits = model.forward_num_pos(np_in, mask_in, grid_id)
                # Panel-level NLL over active slots (matching candidate log-prob scoring scale)
                is_pos_rule = (np_rule < NUM_POS_RULE_COUNT).float()
                pos_weight = (slot_idx < num_slots.unsqueeze(1)).float() * is_pos_rule.unsqueeze(1)
                bce = F.binary_cross_entropy_with_logits(np_pos_logits, mask_target, reduction="none") * pos_weight
                loss_pos = bce.sum() / is_pos_rule.sum().clamp_min(1.0)
                loss = loss + ce_loss(np_rule_logits, np_rule) + ce_loss(np_val_logits, np_target) + loss_pos

            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        val_scalar_loss = 0.0
        val_np_loss = 0.0
        with torch.no_grad():
            for scalar_grid, attr_id, rule_id in DataLoader(scalar_va, batch_size=1024):
                scalar_grid, attr_id, rule_id = scalar_grid.to(device), attr_id.to(device), rule_id.to(device)
                masked_seq, target_val = _mask_grids(scalar_grid, perm_table, rand_perm=False)
                rule_logits, val_logits = model.forward_scalar(masked_seq, attr_id)
                val_scalar_loss += float((ce_loss(rule_logits, rule_id) + ce_loss(val_logits, target_val)).item()) * scalar_grid.size(0)
            val_loss = val_scalar_loss / max(len(scalar_va), 1)
            if np_va is not None:
                for num_grid, mask_grid, grid_id, num_slots, np_rule in DataLoader(np_va, batch_size=1024):
                    num_grid, mask_grid = num_grid.to(device), mask_grid.to(device)
                    grid_id, num_slots, np_rule = grid_id.to(device), num_slots.to(device), np_rule.to(device)
                    np_in, np_target, mask_in, mask_target = _mask_grids(num_grid, perm_table, mask_grid, rand_perm=False)
                    np_rule_logits, np_val_logits, np_pos_logits = model.forward_num_pos(np_in, mask_in, grid_id)
                    is_pos_rule = (np_rule < NUM_POS_RULE_COUNT).float()
                    pos_weight = (slot_idx < num_slots.unsqueeze(1)).float() * is_pos_rule.unsqueeze(1)
                    bce = F.binary_cross_entropy_with_logits(np_pos_logits, mask_target, reduction="none") * pos_weight
                    batch_np_loss = ce_loss(np_rule_logits, np_rule) + ce_loss(np_val_logits, np_target)
                    if is_pos_rule.any():
                        batch_np_loss = batch_np_loss + bce.sum() / is_pos_rule.sum().clamp_min(1.0)
                    val_np_loss += float(batch_np_loss.item()) * num_grid.size(0)
                val_loss += val_np_loss / max(len(np_va), 1)
        val_rule_acc, val_solve_acc = eval_on_problems(model, val_probs)

        metrics = {"loss": val_loss, "rule_acc": val_rule_acc, "solve_acc": val_solve_acc}
        history.append({"epoch": epoch, **metrics})
        key = (val_solve_acc, val_rule_acc, -val_loss)
        mark = ""
        if key > best_key:
            best_key = key
            mark = " *"
            best_info = (epoch, val_loss, val_rule_acc, val_solve_acc)
            torch.save({
                "hparams": model.hparams,
                "configs": args.configs,
                "epoch": epoch,
                "val_metrics": metrics,
                "history": history,
                "state_dict": model.state_dict(),
            }, save_path)

        if epoch in (1, 10, 20, 35, 50, args.epochs) or mark:
            print(f"Ep {epoch:02d}/{args.epochs:02d} | val_loss={val_loss:.4f} | rule={val_rule_acc*100:5.2f}% | solve={val_solve_acc*100:5.2f}%{mark}", flush=True)

    ep, v_loss, r_acc, s_acc = best_info
    print(f"\nBest Transformer @ epoch {ep}: val_loss={v_loss:.4f}, rule_acc={r_acc*100:.2f}%, solve_acc={s_acc*100:.2f}% -> {save_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data/test-1k")
    parser.add_argument("--configs", nargs="+", default=["all"])
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", type=str, default=None)
    parser.add_argument("--save-path", type=str, default=None)
    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("--epochs must be >= 1")

    set_seed(args.seed)
    configs = CONFIGURATIONS if args.configs == ["all"] else args.configs
    tag = args.tag or (configs[0] if len(configs) == 1 else "all")
    save_path = Path(args.save_path) if args.save_path else Path("student_solutions/checkpoints") / f"reasoner_transformer_{tag}.pt"
    train_probs = [load_problem(p, load_images=False) for _, p in get_files(args.data_dir, configs, "train")]
    val_probs = [load_problem(p, load_images=False) for _, p in get_files(args.data_dir, configs, "val")]

    train_transformer(train_probs, val_probs, args, save_path)


if __name__ == "__main__":
    main()
