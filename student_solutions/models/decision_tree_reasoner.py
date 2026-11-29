"""Decision Tree reasoner for RAVEN-I center_single (raw vs generic relational features)."""

import pickle
from pathlib import Path
import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text

from student_solutions.utils.xml_parser import RULES

ATTRS = ("type", "size", "color")
REL_NAMES_8 = [
    "d01", "d12", "d34", "d45", "d67",
    "diff_r1", "diff_r2", "diff_r12", "diff_r13",
    "sum_r1", "sum_r2", "sub_r1", "sub_r2",
    "uniq_r1", "uniq_r2", "uniq_r3", "symdiff_r12", "r3_not_r1",
]
REL_NAMES_9 = [
    "d01", "d12", "d34", "d45", "d67", "d78",
    "diff_r1", "diff_r2", "diff_r3", "diff_r13a", "diff_r13b",
    "sum_c13", "sum_c23", "sub_c13", "sub_c23",
    "uniq_r1", "uniq_r2", "uniq_r3", "symdiff_r12", "symdiff_r13", "symdiff_r23",
]


def extract_context_features(vals, mode="rel"):
    """Extract raw or generic relational features from 8 context attribute values."""
    v = [int(x) for x in vals]
    if mode == "raw":
        return v
    if mode != "rel":
        raise ValueError(f"Unsupported feature mode: {mode}")
    d01, d12, d34, d45, d67 = v[1] - v[0], v[2] - v[1], v[4] - v[3], v[5] - v[4], v[7] - v[6]
    s1, s2, r3 = set(v[0:3]), set(v[3:6]), set(v[6:8])
    return [
        d01, d12, d34, d45, d67,
        abs(d12 - d01), abs(d45 - d34), abs(d34 - d01), abs(d67 - d01),
        v[0] + v[1] - v[2], v[3] + v[4] - v[5], v[0] - v[1] - v[2], v[3] - v[4] - v[5],
        len(s1), len(s2), len(r3), len(s1 ^ s2), len(r3 - s1),
    ]


def extract_matrix_features(vals9, mode="rel"):
    """Extract raw or generic relational features from a full 3x3 attribute matrix."""
    v = [int(x) for x in vals9]
    if mode == "raw":
        return v
    if mode != "rel":
        raise ValueError(f"Unsupported feature mode: {mode}")
    d01, d12, d34, d45, d67, d78 = v[1] - v[0], v[2] - v[1], v[4] - v[3], v[5] - v[4], v[7] - v[6], v[8] - v[7]
    s1, s2, s3 = set(v[0:3]), set(v[3:6]), set(v[6:9])
    a1, a2, a3 = v[0] + v[1] - v[2], v[3] + v[4] - v[5], v[6] + v[7] - v[8]
    b1, b2, b3 = v[0] - v[1] - v[2], v[3] - v[4] - v[5], v[6] - v[7] - v[8]
    return [
        d01, d12, d34, d45, d67, d78,
        abs(d12 - d01), abs(d45 - d34), abs(d78 - d67), abs(d67 - d01), abs(d78 - d01),
        abs(a3 - a1), abs(a3 - a2), abs(b3 - b1), abs(b3 - b2),
        len(s1), len(s2), len(s3), len(s1 ^ s2), len(s1 ^ s3), len(s2 ^ s3),
    ]


class DecisionTreeReasoner:
    """Pair of Decision Trees per attribute: one for rule ID, one for candidate validity."""

    def __init__(self, mode="rel", max_depth=6, seed=42):
        self.mode = mode
        self.max_depth = max_depth
        self.seed = seed
        self.rule_trees = {}
        self.cand_trees = {}

    def fit(self, problems):
        """Train rule-classification and candidate-scoring trees from parsed problems."""
        for attr in ATTRS:
            off = 1 if attr == "type" else 0
            x_rule, y_rule, x_cand, y_cand = [], [], [], []
            for p in problems:
                ctx = [p["panels"][i][0][attr] - off for i in range(8)]
                r_map = {a: r for r, a in p["rules"][0]}
                x_rule.append(extract_context_features(ctx, self.mode))
                y_rule.append(RULES.index(r_map[attr.capitalize()]))

                gt_val = p["panels"][8 + p["target"]][0][attr] - off
                for k in range(8):
                    cv = p["panels"][8 + k][0][attr] - off
                    x_cand.append(extract_matrix_features(ctx + [cv], self.mode))
                    y_cand.append(1 if cv == gt_val else 0)

            self.rule_trees[attr] = DecisionTreeClassifier(max_depth=self.max_depth, random_state=self.seed).fit(x_rule, y_rule)
            self.cand_trees[attr] = DecisionTreeClassifier(max_depth=self.max_depth, random_state=self.seed).fit(x_cand, y_cand)
        return self

    def solve_from_arrays(self, type_arr, size_arr, color_arr):
        """Infer rules and rank 8 candidates from (16, 2) or (16,) integer arrays."""
        arrs = {
            a: (np.asarray(arr)[:, 0] if np.asarray(arr).ndim == 2 else np.asarray(arr))
            for a, arr in zip(ATTRS, (type_arr, size_arr, color_arr))
        }
        scores = np.zeros(8, dtype=np.float64)
        comp_rules = [("Constant", "Number/Position")]
        for attr in ATTRS:
            ctx = [int(x) for x in arrs[attr][:8]]
            r_idx = int(self.rule_trees[attr].predict([extract_context_features(ctx, self.mode)])[0])
            comp_rules.append((RULES[r_idx], attr.capitalize()))
            feats = [extract_matrix_features(ctx + [int(arrs[attr][8 + k])], self.mode) for k in range(8)]
            probs = self.cand_trees[attr].predict_proba(feats)[:, 1]
            scores += np.log(probs + 1e-6)
        return {"rules": [comp_rules], "scores": scores, "answer": int(np.argmax(scores))}

    def describe_rule_tree(self, attr, max_depth=3):
        """Return a human-readable text representation of the learned rule tree."""
        tree = self.rule_trees[attr]
        names = [f"v{i}" for i in range(8)] if self.mode == "raw" else REL_NAMES_8
        class_names = [RULES[int(c)] for c in tree.classes_]
        return export_text(tree, feature_names=names, class_names=class_names, max_depth=max_depth)

    def save(self, path):
        """Serialize reasoner to disk using pickle."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path):
        """Load pickled DecisionTreeReasoner from disk."""
        with open(path, "rb") as f:
            return pickle.load(f)
