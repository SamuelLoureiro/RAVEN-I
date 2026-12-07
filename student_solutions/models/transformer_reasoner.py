import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from student_solutions.utils.xml_parser import RULES

ATTRS = ("type", "size", "color")
MIXED_TOKEN = 10
MASK_TOKEN = 11
NUM_POS_RULE_COUNT = 4  # First 4 entries in NP_CLASSES constrain Position slots
NP_CLASSES = [
    ("Constant", "Number/Position"),
    ("Progression", "Position"),
    ("Arithmetic", "Position"),
    ("Distribute_Three", "Position"),
    ("Progression", "Number"),
    ("Arithmetic", "Number"),
    ("Distribute_Three", "Number"),
]


def _encode_scalar_col(attr_arr, comp_idx, attr_idx, uniform_arr):
    col = []
    for p in range(16):
        val = int(attr_arr[p, comp_idx])
        is_uniform = (uniform_arr is None or uniform_arr[p, comp_idx, attr_idx] > 0.5) and val >= 0
        col.append(val if is_uniform else MIXED_TOKEN)
    return col


class TransformerReasoner(nn.Module):
    def __init__(self, d_model=128, nhead=4, num_layers=4, dim_feedforward=512, dropout=0.1):
        super().__init__()
        self.hparams = {
            "d_model": d_model,
            "nhead": nhead,
            "num_layers": num_layers,
            "dim_feedforward": dim_feedforward,
            "dropout": dropout,
        }
        self.val_emb = nn.Embedding(12, d_model)
        self.pos_emb = nn.Embedding(9, d_model)
        self.attr_emb = nn.Embedding(4, d_model)
        self.pos_mask_proj = nn.Linear(9, d_model)
        self.grid_emb = nn.Embedding(2, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.rule_head = nn.Linear(d_model, 4)
        self.val_head = nn.Linear(d_model, 11)
        self.np_rule_head = nn.Linear(d_model, 7)
        self.pos_head = nn.Linear(d_model, 9)

    def forward_scalar(self, seqs, attr_ids):
        grid_pos = torch.arange(9, device=seqs.device).unsqueeze(0)
        hidden = self.val_emb(seqs) + self.pos_emb(grid_pos) + self.attr_emb(attr_ids).unsqueeze(1)
        mask_feat = self.encoder(hidden)[:, 8]
        return self.rule_head(mask_feat), self.val_head(mask_feat)

    def forward_num_pos(self, num_seqs, mask_seqs, grid_ids):
        grid_pos = torch.arange(9, device=num_seqs.device).unsqueeze(0)
        masked_pos = mask_seqs.clone()
        masked_pos[:, 8, :] = 0.0  # Never expose candidate slot mask at cell 8
        attr_np = torch.full((num_seqs.size(0),), 3, dtype=torch.long, device=num_seqs.device)
        hidden = (
            self.val_emb(num_seqs)
            + self.pos_mask_proj(masked_pos)
            + self.grid_emb(grid_ids).unsqueeze(1)
            + self.pos_emb(grid_pos)
            + self.attr_emb(attr_np).unsqueeze(1)
        )
        mask_feat = self.encoder(hidden)[:, 8]
        return self.np_rule_head(mask_feat), self.val_head(mask_feat), self.pos_head(mask_feat)

    def _run_scalar_queries(self, scalar_seqs, scalar_attrs, batch_size, device):
        rule_preds, val_logprobs = [], []
        for start in range(0, len(scalar_seqs), batch_size):
            seq_batch = torch.tensor(scalar_seqs[start : start + batch_size], dtype=torch.long, device=device)
            attr_batch = torch.tensor(scalar_attrs[start : start + batch_size], dtype=torch.long, device=device)
            rule_logits, val_logits = self.forward_scalar(seq_batch, attr_batch)
            rule_preds.append(rule_logits.argmax(dim=-1).cpu().numpy())
            val_logprobs.append(F.log_softmax(val_logits, dim=-1).cpu().numpy())
        all_rules = np.concatenate(rule_preds, axis=0) if rule_preds else np.empty((0,), dtype=np.int64)
        all_lps = np.concatenate(val_logprobs, axis=0) if val_logprobs else np.empty((0, 11), dtype=np.float32)
        return all_rules, all_lps

    def _run_num_pos_queries(self, np_num_seqs, np_mask_seqs, np_grid_ids, batch_size, device):
        rule_probs, num_lps, pos_true_lps, pos_false_lps = [], [], [], []
        for start in range(0, len(np_num_seqs), batch_size):
            num_batch = torch.tensor(np_num_seqs[start : start + batch_size], dtype=torch.long, device=device)
            mask_batch = torch.tensor(np.stack(np_mask_seqs[start : start + batch_size]), dtype=torch.float32, device=device)
            grid_batch = torch.tensor(np_grid_ids[start : start + batch_size], dtype=torch.long, device=device)
            rule_logits, num_logits, pos_logits = self.forward_num_pos(num_batch, mask_batch, grid_batch)
            rule_probs.append(F.softmax(rule_logits, dim=-1).cpu().numpy())
            num_lps.append(F.log_softmax(num_logits, dim=-1).cpu().numpy())
            pos_true_lps.append(F.logsigmoid(pos_logits).cpu().numpy())
            pos_false_lps.append(F.logsigmoid(-pos_logits).cpu().numpy())
        if not rule_probs:
            return (
                np.empty((0, 7), dtype=np.float32),
                np.empty((0, 11), dtype=np.float32),
                np.empty((0, 9), dtype=np.float32),
                np.empty((0, 9), dtype=np.float32),
            )
        return (
            np.concatenate(rule_probs, axis=0),
            np.concatenate(num_lps, axis=0),
            np.concatenate(pos_true_lps, axis=0),
            np.concatenate(pos_false_lps, axis=0),
        )

    def solve_batch(self, items, batch_size=512, device=None):
        if device is None:
            device = next(self.parameters()).device

        scalar_seqs, scalar_attrs, scalar_cands, scalar_meta = [], [], [], []
        np_num_seqs, np_mask_seqs, np_grid_ids, np_meta = [], [], [], []
        results = []

        for item_idx, (t_arr, s_arr, c_arr, n_arr, pos_arr, n_comp, num_slots, uni_arr) in enumerate(items):
            slots = [num_slots] * n_comp if isinstance(num_slots, int) else list(num_slots)
            results.append({
                "rules": [[("Constant", "Number/Position"), None, None, None] for _ in range(n_comp)],
                "scores": np.zeros(8, dtype=np.float64),
            })
            for comp_idx in range(n_comp):
                slots_count = slots[comp_idx]
                if slots_count > 1:
                    if n_arr is None or pos_arr is None:
                        raise ValueError("Multi-slot configurations require both number and position arrays.")
                    masks = np.zeros((9, 9), dtype=np.float32)
                    masks[:8, :slots_count] = pos_arr[:8, comp_idx, :slots_count]
                    num_seq = [int(v) if 0 <= int(v) < 10 else MIXED_TOKEN for v in n_arr[:8, comp_idx]]
                    np_num_seqs.append(num_seq + [MASK_TOKEN])
                    np_mask_seqs.append(masks)
                    np_grid_ids.append(0 if slots_count <= 4 else 1)
                    np_meta.append((item_idx, comp_idx, slots_count, n_arr, pos_arr))

                for attr_idx, attr_arr in enumerate((t_arr, s_arr, c_arr)):
                    col = _encode_scalar_col(attr_arr, comp_idx, attr_idx, uni_arr)
                    scalar_seqs.append(col[:8] + [MASK_TOKEN])
                    scalar_attrs.append(attr_idx)
                    scalar_cands.append(col[8:])
                    scalar_meta.append((item_idx, comp_idx, attr_idx))

        was_training = self.training
        self.eval()
        with torch.no_grad():
            scalar_rule_preds, scalar_logprobs = self._run_scalar_queries(scalar_seqs, scalar_attrs, batch_size, device)
            np_rule_probs, np_num_logprobs, pos_true_logprobs, pos_false_logprobs = self._run_num_pos_queries(
                np_num_seqs, np_mask_seqs, np_grid_ids, batch_size, device
            )
        if was_training:
            self.train()

        for q_idx, (item_idx, comp_idx, slots_count, n_arr, pos_arr) in enumerate(np_meta):
            rule_probs = np_rule_probs[q_idx]
            results[item_idx]["rules"][comp_idx][0] = NP_CLASSES[int(np.argmax(rule_probs))]
            prob_pos = float(rule_probs[:NUM_POS_RULE_COUNT].sum())
            prob_num = float(rule_probs[NUM_POS_RULE_COUNT:].sum())
            for k in range(8):
                cand_num = int(n_arr[8 + k, comp_idx])
                cand_num_idx = cand_num if 0 <= cand_num < 10 else MIXED_TOKEN
                cand_mask = pos_arr[8 + k, comp_idx, :slots_count]
                pos_score = float((cand_mask * pos_true_logprobs[q_idx, :slots_count] + (1.0 - cand_mask) * pos_false_logprobs[q_idx, :slots_count]).sum())
                num_score = float(np_num_logprobs[q_idx, cand_num_idx])
                results[item_idx]["scores"][k] += prob_pos * pos_score + prob_num * num_score

        for q_idx, (item_idx, comp_idx, attr_idx) in enumerate(scalar_meta):
            results[item_idx]["rules"][comp_idx][1 + attr_idx] = (RULES[int(scalar_rule_preds[q_idx])], ATTRS[attr_idx].capitalize())
            cand_vals = scalar_cands[q_idx]
            for k in range(8):
                results[item_idx]["scores"][k] += float(scalar_logprobs[q_idx, cand_vals[k]])

        for res in results:
            res["answer"] = int(np.argmax(res["scores"]))
        return results

    def solve_from_arrays(self, type_arr, size_arr, color_arr, number_arr=None, pos_mask_arr=None, num_components=1, num_slots=1, uniform_arr=None, device=None):
        item = (type_arr, size_arr, color_arr, number_arr, pos_mask_arr, num_components, num_slots, uniform_arr)
        return self.solve_batch([item], device=device)[0]
