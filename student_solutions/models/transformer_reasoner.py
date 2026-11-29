"""Masked 3x3 Grid Transformer reasoner operating directly on raw attribute integers."""

import numpy as np
import torch
import torch.nn as nn

from student_solutions.utils.xml_parser import RULES

ATTRS = ("type", "size", "color")
MASK_TOKEN = 10


class TransformerReasoner(nn.Module):
    """Transformer encoder predicting the row-wise rule and masked 9th cell value."""

    def __init__(self, d_model=64, nhead=4, num_layers=3, dim_feedforward=256, dropout=0.1):
        super().__init__()
        self.hparams = {
            "d_model": d_model,
            "nhead": nhead,
            "num_layers": num_layers,
            "dim_feedforward": dim_feedforward,
            "dropout": dropout,
        }
        self.val_emb = nn.Embedding(11, d_model)
        self.pos_emb = nn.Embedding(9, d_model)
        self.attr_emb = nn.Embedding(3, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.rule_head = nn.Linear(d_model, 4)
        self.val_head = nn.Linear(d_model, 10)

    def forward(self, seqs, attr_ids):
        """Return (rule_logits, val_logits) from [v0..v7, MASK] sequences and attribute IDs."""
        pos = torch.arange(9, device=seqs.device).unsqueeze(0)
        h = self.val_emb(seqs) + self.pos_emb(pos) + self.attr_emb(attr_ids).unsqueeze(1)
        mask_feat = self.encoder(h)[:, 8]
        return self.rule_head(mask_feat), self.val_head(mask_feat)

    def solve_from_arrays(self, type_arr, size_arr, color_arr, device=None):
        """Infer rules and rank 8 candidates from (16, 2) or (16,) integer arrays."""
        if device is None:
            device = next(self.parameters()).device
        arrs = [
            (np.asarray(arr)[:, 0] if np.asarray(arr).ndim == 2 else np.asarray(arr))
            for arr in (type_arr, size_arr, color_arr)
        ]
        seqs = torch.tensor(
            [[int(x) for x in arr[:8]] + [MASK_TOKEN] for arr in arrs],
            dtype=torch.long,
            device=device,
        )
        attr_ids = torch.arange(3, dtype=torch.long, device=device)

        was_training = self.training
        self.eval()
        with torch.no_grad():
            rule_logits, val_logits = self(seqs, attr_ids)
        if was_training:
            self.train()

        pred_rules = rule_logits.argmax(dim=-1).cpu().tolist()
        log_probs = torch.log_softmax(val_logits, dim=-1).cpu().numpy()

        scores = np.zeros(8, dtype=np.float64)
        for k in range(8):
            scores[k] = sum(float(log_probs[i, int(arrs[i][8 + k])]) for i in range(3))

        comp_rules = [("Constant", "Number/Position")]
        for i, attr in enumerate(ATTRS):
            comp_rules.append((RULES[pred_rules[i]], attr.capitalize()))
        return {"rules": [comp_rules], "scores": scores, "answer": int(np.argmax(scores))}
