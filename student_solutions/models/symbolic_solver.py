"""Symbolic rule solver for RAVEN-I (works on XML ground truth and CNN predictions)."""

import numpy as np

RULE_PRIORITY = ["Constant", "Progression", "Arithmetic", "Distribute_Three"]


def _shift_pos(pos_set, delta, num_slots):
    return frozenset((i + delta) % num_slots for i in pos_set)


def _scalar_scores(vals, allow_arithmetic=True, offset=0):
    v = [int(x) for x in vals]
    s1, s2, r3 = set(v[0:3]), set(v[3:6]), set(v[6:8])

    const_hits = (v[0] == v[1]) + (v[1] == v[2]) + (v[3] == v[4]) + (v[4] == v[5]) + (v[6] == v[7])
    const_sc = const_hits / 5.0

    best_prog_sc, best_prog_val = -1.0, v[7]
    for d in (-2, -1, 1, 2):
        hits = (
            (v[1] - v[0] == d)
            + (v[2] - v[1] == d)
            + (v[4] - v[3] == d)
            + (v[5] - v[4] == d)
            + (v[7] - v[6] == d)
        )
        sc = hits / 5.0
        if sc > best_prog_sc:
            best_prog_sc, best_prog_val = sc, v[7] + d

    add_sc = ((v[2] == v[0] + v[1] + offset) + (v[5] == v[3] + v[4] + offset)) / 2.0
    sub_sc = ((v[2] == v[0] - v[1] - offset) + (v[5] == v[3] - v[4] - offset)) / 2.0
    if add_sc >= sub_sc:
        arith_sc, arith_val = add_sc, v[6] + v[7] + offset
    else:
        arith_sc, arith_val = sub_sc, v[6] - v[7] - offset

    base_row = s1 if len(s1) == 3 else s2
    rem = base_row - r3
    dist_hits = (
        (len(s1) == 3)
        + (len(s2) == 3)
        + (s1 == s2)
        + (v[6] != v[7] and r3.issubset(s1 | s2))
    )
    dist_sc = dist_hits / 4.0

    scores = {
        "Constant": const_sc,
        "Progression": best_prog_sc,
        "Arithmetic": arith_sc if allow_arithmetic else 0.0,
        "Distribute_Three": dist_sc,
    }
    preds = {
        "Constant": v[7],
        "Progression": best_prog_val,
        "Arithmetic": arith_val if allow_arithmetic else None,
        "Distribute_Three": next(iter(rem)) if len(rem) == 1 else None,
    }
    return scores, preds


def infer_scalar_rule(vals, allow_arithmetic=True, offset=0, uniform_panels=None):
    if uniform_panels is not None and not all(uniform_panels):
        scores = {"Constant": 1.0, "Progression": 0.0, "Arithmetic": 0.0, "Distribute_Three": 0.0}
        return "Constant", None, scores
    scores, preds = _scalar_scores(vals, allow_arithmetic, offset)
    best_rule = max(RULE_PRIORITY, key=scores.get)
    return best_rule, preds[best_rule], scores


def infer_num_pos_rule(numbers, pos_sets, num_slots):
    if num_slots == 1:
        return "Constant", "Number/Position", pos_sets[7]

    p = pos_sets
    cands = []

    const_hits = (p[0] == p[1]) + (p[1] == p[2]) + (p[3] == p[4]) + (p[4] == p[5]) + (p[6] == p[7])
    cands.append(("Constant", "Number/Position", const_hits / 5.0, p[7]))

    best_prog_sc, best_prog_val = -1.0, p[7]
    for d in (-2, -1, 1, 2):
        hits = (
            (_shift_pos(p[0], d, num_slots) == p[1])
            + (_shift_pos(p[1], d, num_slots) == p[2])
            + (_shift_pos(p[3], d, num_slots) == p[4])
            + (_shift_pos(p[4], d, num_slots) == p[5])
            + (_shift_pos(p[6], d, num_slots) == p[7])
        )
        sc = hits / 5.0
        if sc > best_prog_sc:
            best_prog_sc, best_prog_val = sc, _shift_pos(p[7], d, num_slots)
    cands.append(("Progression", "Position", best_prog_sc, best_prog_val))

    u_sc = ((p[2] == (p[0] | p[1])) + (p[5] == (p[3] | p[4]))) / 2.0
    d_sc = ((p[2] == (p[0] - p[1])) + (p[5] == (p[3] - p[4]))) / 2.0
    if u_sc >= d_sc:
        cands.append(("Arithmetic", "Position", u_sc, p[6] | p[7]))
    else:
        cands.append(("Arithmetic", "Position", d_sc, p[6] - p[7]))

    s1, s2 = {p[0], p[1], p[2]}, {p[3], p[4], p[5]}
    base_row = s1 if len(s1) == 3 else s2
    rem = base_row - {p[6], p[7]}
    dist_hits = (
        (len(s1) == 3)
        + (len(s2) == 3)
        + (s1 == s2)
        + (p[6] != p[7] and {p[6], p[7]}.issubset(s1 | s2))
    )
    cands.append(("Distribute_Three", "Position", dist_hits / 4.0, next(iter(rem)) if len(rem) == 1 else None))

    num_scores, num_preds = _scalar_scores(numbers, allow_arithmetic=True, offset=1)
    for r in ("Progression", "Arithmetic", "Distribute_Three"):
        cands.append((r, "Number", num_scores[r], num_preds[r]))

    # Order of cands already enforces tie-break priority: Number/Position > Position > Number
    best = cands[0]
    for cand in cands[1:]:
        if cand[2] > best[2]:
            best = cand
    return best[0], best[1], best[3]


def _match_scalar(cand_cp, p7_cp, attr, rule, expected, regen):
    vals = [e[attr] for e in cand_cp["entities"]]
    uniform = len(set(vals)) == 1
    if rule == "Constant":
        if regen:
            return 1.0  # I-RAVEN resamples non-uniform attributes when Number changes
        if expected is not None:
            if uniform and vals[0] == expected:
                return 1.0
            return 0.5 / (1.0 + abs(vals[0] - expected))
        return 1.0 if vals == [e[attr] for e in p7_cp["entities"]] else 0.2
    if not uniform:
        return 0.0
    if expected is None:
        return 0.5
    if vals[0] == expected:
        return 1.0
    return 0.5 / (1.0 + abs(vals[0] - expected))


def _match_num_pos(cand_cp, attr, expected):
    if expected is None:
        return 0.5
    if attr in ("Number/Position", "Position"):
        cpos = frozenset(cand_cp["positions"])
        if cpos == expected:
            return 1.0
        union_len = len(cpos | expected)
        return 0.5 * len(cpos & expected) / union_len if union_len else 0.0
    if cand_cp["number"] == expected:
        return 1.0
    return 0.5 / (1.0 + abs(cand_cp["number"] - expected))


def solve_problem(panels):
    rules = []
    scores = np.zeros(8, dtype=np.float64)

    for c in range(len(panels[0])):
        numbers = [panels[p][c]["number"] for p in range(8)]
        pos_sets = [frozenset(panels[p][c]["positions"]) for p in range(8)]
        np_rule, np_attr, np_exp = infer_num_pos_rule(numbers, pos_sets, panels[0][c]["num_slots"])
        regen = (np_attr == "Number") or (np_rule == "Arithmetic")

        comp_rules = [(np_rule, np_attr)]
        specs = {}
        for attr, allow_arith, offset in [("type", False, 0), ("size", True, 1), ("color", True, 0)]:
            vals = [panels[p][c][attr] for p in range(8)]
            uni = [len({e[attr] for e in panels[p][c]["entities"]}) == 1 for p in range(8)]
            r_name, exp, _ = infer_scalar_rule(vals, allow_arith, offset, uni)
            comp_rules.append((r_name, attr.capitalize()))
            specs[attr] = (r_name, exp)
        rules.append(comp_rules)

        for k in range(8):
            scores[k] += _match_num_pos(panels[8 + k][c], np_attr, np_exp)
            for attr, (r_name, exp) in specs.items():
                scores[k] += _match_scalar(panels[8 + k][c], panels[7][c], attr, r_name, exp, regen)

    return {"rules": rules, "scores": scores, "answer": int(np.argmax(scores))}


def solve_from_arrays(type_arr, size_arr, color_arr, number_arr=None, pos_mask_arr=None, num_components=1, num_slots=1):
    panels = []
    for p in range(16):
        comps = []
        for c in range(num_components):
            if pos_mask_arr is not None:
                pos = [int(i) for i in np.where(pos_mask_arr[p, c, :num_slots] > 0.5)[0]]
            else:
                pos = [0]
            ent = {"type": int(type_arr[p, c]) + 1, "size": int(size_arr[p, c]), "color": int(color_arr[p, c])}
            comps.append({
                "number": int(number_arr[p, c]) if number_arr is not None else 0,
                "num_slots": num_slots,
                "positions": pos,
                "entities": [ent],
                **ent,
            })
        panels.append(comps)
    return solve_problem(panels)
