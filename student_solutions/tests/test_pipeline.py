from pathlib import Path
import numpy as np
import pytest
import torch

from student_solutions.evaluation.metrics import evaluate_attributes, evaluate_rules, position_metrics
from student_solutions.models.perception import ATTR_CLASSES, PerceptionNet
from student_solutions.models.transformer_reasoner import TransformerReasoner
from student_solutions.utils.data_loader import _file_sort_key, _pack_panel
from student_solutions.utils.xml_parser import decode_answer_mods, decode_meta_matrix, parse_xml


def test_decode_meta_matrix_and_answer_mods():
    meta = np.zeros((12, 9), dtype=np.uint8)
    meta[0, 0] = 1  # Constant
    meta[0, 4] = 1  # Number
    meta[0, 5] = 1  # Position
    meta[4, 1] = 1  # Progression
    meta[4, 6] = 1  # Type
    rules = decode_meta_matrix(meta)
    assert rules == [[("Constant", "Number/Position")], [("Progression", "Type")]]

    # (16, 5) standard 2-component layout
    mods16 = np.zeros((16, 5), dtype=np.uint8)
    mods16[0, 2] = 1  # cand 0, comp 0, Type
    mods16[3, 4] = 1  # cand 1, comp 1, Color
    decoded16 = decode_answer_mods(mods16, num_components=2)
    assert decoded16[0] == [(0, "Type")]
    assert decoded16[1] == [(1, "Color")]

    # (24, 5) mesh layout: comp 0 at offset 0, comp 1 at offset 2
    mods24 = np.zeros((24, 5), dtype=np.uint8)
    mods24[0, 2] = 1  # cand 0, comp 0, Type
    mods24[2, 4] = 1  # cand 0, comp 1, Color
    decoded24 = decode_answer_mods(mods24, num_components=2)
    assert decoded24[0] == [(0, "Type"), (1, "Color")]


def test_parse_xml_real_sample():
    sample = Path("data/test-1k/center_single/RAVEN_0_train.xml")
    if not sample.exists():
        pytest.skip("data/test-1k not generated")
    parsed = parse_xml(sample)
    assert len(parsed["panels"]) == 16
    assert len(parsed["rules"]) >= 1


def test_pack_panel_uniform_and_type_validation():
    comp_uniform = {
        "type": 1,
        "size": 2,
        "color": 3,
        "number": 0,
        "num_slots": 4,
        "position_mask": np.array([1, 0, 0, 0], dtype=np.uint8),
        "entities": [{"type": 1, "size": 2, "color": 3}],
    }
    t, s, c, n, pos_m, pos_v, uni = _pack_panel([comp_uniform])
    assert t[0] == 0 and t[1] == -1
    assert s[0] == 2 and c[0] == 3 and n[0] == 0
    assert pos_m[0, 0] == 1.0 and pos_v[0, 3] == 1.0 and pos_v[0, 4] == 0.0
    assert np.allclose(uni[0], [1.0, 1.0, 1.0])

    comp_mixed = {
        "type": 2,
        "size": 1,
        "color": 0,
        "number": 1,
        "num_slots": 4,
        "position_mask": np.array([1, 1, 0, 0], dtype=np.uint8),
        "entities": [{"type": 2, "size": 1, "color": 0}, {"type": 3, "size": 1, "color": 5}],
    }
    t2, s2, c2, _, _, _, uni2 = _pack_panel([comp_mixed])
    assert t2[0] == -1 and s2[0] == 1 and c2[0] == -1
    assert np.allclose(uni2[0], [0.0, 1.0, 0.0])

    comp_bad_type = dict(comp_uniform, type=6)
    with pytest.raises(ValueError):
        _pack_panel([comp_bad_type])

    assert _file_sort_key(Path("custom_file.npz"))[0] == 1
    assert _file_sort_key(Path("RAVEN_12_test.npz")) == (0, 12, "RAVEN_12_test")


def test_perception_net_always_3d():
    x = torch.zeros(2, 1, 160, 160)
    for backbone in ("cnn", "resnet18"):
        for n_comp in (1, 2):
            net = PerceptionNet(backbone=backbone, attrs=("type", "size", "color"), num_components=n_comp, pool_size=2)
            out = net(x)
            for attr, logits in out.items():
                assert logits.shape == (2, n_comp, ATTR_CLASSES[attr])


def test_transformer_anti_shortcut_and_guards():
    model = TransformerReasoner(d_model=32, nhead=4, num_layers=1, dim_feedforward=64)
    t = np.zeros((16, 2), dtype=np.int64)
    s = np.ones((16, 2), dtype=np.int64)
    c = np.full((16, 2), 2, dtype=np.int64)
    n = np.zeros((16, 2), dtype=np.int64)
    pos = np.zeros((16, 2, 9), dtype=np.float32)
    pos[:, 0, 0] = 1.0

    res1 = model.solve_batch([(t, s, c, n, pos, 1, (4,), None)])[0]
    t_mod = t.copy()
    t_mod[8:] = 4
    pos_mod = pos.copy()
    pos_mod[8:, 0, 1] = 1.0
    res2 = model.solve_batch([(t_mod, s, c, n, pos_mod, 1, (4,), None)])[0]
    assert res1["rules"] == res2["rules"]

    n_neg = n.copy()
    n_neg[8:, 0] = -1
    res_neg = model.solve_batch([(t, s, c, n_neg, pos, 1, (4,), None)])[0]
    assert 0 <= res_neg["answer"] < 8

    with pytest.raises(ValueError):
        model.solve_batch([(t, s, c, None, None, 1, (4,), None)])


def test_metrics_guards_and_joint_accuracy():
    attr_res = evaluate_attributes({"type": np.full((4, 2), -1)}, {"type": np.zeros((4, 2))})
    assert attr_res["type"] == {"accuracy": None, "macro_f1": None}

    true_r = [[("Constant", "Number/Position"), ("Progression", "Type")]]
    pred_mismatch_attr = [[("Constant", "Number"), ("Progression", "Type")]]
    m1 = evaluate_rules([true_r], [pred_mismatch_attr])
    assert m1["accuracy"] == 1.0
    assert m1["joint_accuracy"] == 0.5

    pred_missing = [[("Constant", "Number/Position")]]
    m2 = evaluate_rules([true_r], [pred_missing])
    assert m2["accuracy"] == 0.5
    assert m2["joint_accuracy"] == 0.5

    gt_pos = np.zeros((2, 2, 9), dtype=np.float32)
    gt_pos[:, 0, :2] = 1.0
    pos_valid = np.zeros((2, 2, 9), dtype=np.float32)
    pos_valid[:, 0, :4] = 1.0
    slot_acc, slot_f1, exact = position_metrics(gt_pos, gt_pos, pos_valid)
    assert slot_acc == 1.0 and slot_f1 == 1.0 and exact == 1.0

    pos_valid_1 = np.zeros((2, 2, 9), dtype=np.float32)
    pos_valid_1[:, 0, 0] = 1.0
    assert position_metrics(gt_pos, gt_pos, pos_valid_1) == (None, None, None)
