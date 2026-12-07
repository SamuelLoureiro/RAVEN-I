# RAVEN-I Symbolic Representation Learning

**Author:** Samuel *(add full surname before final submission)*  
**Module:** IAS — ENIB (2026)

---

## 1. Implementation of Requirements

We follow a **two-stage neuro-symbolic pipeline** across all **7 spatial configurations** of RAVEN-I, choosing **`TransformerReasoner`** as the sole learned reasoning model (agreed with the instructor):

- **Phase 1 — Data Generation (`I-RAVEN/`):** Uses the provided generator (`I-RAVEN/main.py`, `--seed 42`) with deterministic **60% train / 20% val / 20% test** splits for `data/test-1k` (7,000 problems) and `data/RAVEN-10k` (70,000 problems).
- **Phase 2 — Data Exploration (`notebooks/exploration.ipynb`):**
  - Displays 3×3 context grids + 8 candidates with ground-truth highlighting and distractor modifications (`meta_answer_mods`).
  - Parses `.xml` annotations and `meta_matrix`, verifying **7,000 / 7,000** `.npz` ↔ `.xml` consistency (`0` errors) in `test-1k`.
  - Computes rule, configuration, attribute, and split distributions (`Arithmetic = 0` on `Type`; `Color = 0` over-represented due to white outer shapes in `in_*_out_center_single`).
- **Phase 3 — Stage 1 Perception (`student_solutions/models/perception.py`, `training/train_perception.py`):**
  - `PerceptionNet`: 1-channel `resnet18` (and lightweight `cnn` option) with `AdaptiveAvgPool2d((3, 3))` preserving 3×3 grid topology, trained with XML supervision (`CrossEntropyLoss(ignore_index=-1)` + masked `BCEWithLogitsLoss`).
  - Predicts 2 component slots per panel for `type` (5), `size` (6), `color` (10), `number` (9), 9-slot multi-label `position`, and `uniform` flags (3).
- **Phase 3 — Stage 2 Rule Inference (`student_solutions/models/transformer_reasoner.py`, `training/train_transformer.py`):**
  - `TransformerReasoner` (801,823 params, `d_model=128, nhead=4, num_layers=4`): **Masked 3×3 Grid Transformer** encoding `[panel_0..7, MASK]` (scalar tokens `0..9`, `MIXED_TOKEN=10`, `MASK_TOKEN=11`, plus `pos_mask_proj` & `grid_emb` for 4/9-slot grids).
  - Predicts rules (`rule_head`, `np_rule_head`) and missing-cell distributions (`val_head`, `pos_head`) **without seeing candidates** (prevents candidate shortcutting), then scores candidates `0..7` by summed log-probabilities.
- **Phase 4 — Evaluation & Analysis (`student_solutions/evaluation/metrics.py`, `eval_pipeline.py`, `demo.py`):**
  - Evaluates **Regime 1 (XML Ground Truth)** vs **Regime 2 (Predicted Perception)**, Macro-F1, `SlotF1`, `JointAcc`, confusion matrices, per-configuration breakdowns, error propagation (`0-err` vs `>=1-err`), Gaussian noise stress test, and visual demo plots.

---

## 2. Adaptations & Variants Implemented

- **`uniform` head & `MIXED_TOKEN`:** Non-uniform multi-object panels (`Uniformity=False`) are masked (`-1`) during scalar perception training to avoid arbitrary `entities[0]` labels and encoded as `MIXED_TOKEN` for the Transformer.
- **Row-permutation data augmentation (`PERM_LIST`):** Exact `3! = 6` row permutations during Transformer training (column permutations are invalid for directional `Progression`/`Arithmetic`).
- **Panel-level NLL `position` loss:** Sums BCE over active slots (`bce.sum() / is_pos_rule.sum()`) rather than averaging per slot, matching candidate log-probability scoring scale.
- **Error propagation & noise stress testing:** Evaluates `eval_pipeline.py` under clean predictions and Gaussian pixel noise (`--noise-std 0.10`), saving JSON reports, training curves, and confusion matrices in `results/`.

---

## 3. Experimental Results (Test Set)

All metrics below are reproduced by running `eval_pipeline.py` (confusion matrices, training curves, JSON reports, and demo plots are generated locally under `results/`).

| Dataset / Regime | `n` | Perception Acc (`Type` / `Size` / `Color` / `Num` / `PosSlotF1`) | `RuleAcc` / `RuleF1` | `JointAcc` | Solve Acc (random = 12.5%) |
|---|---:|---|---|---|---|
| `test-1k` — Regime 1 (XML GT) | 1,400 | — | 99.41% / 99.15% | 99.26% | **96.21% ± 1.00%** |
| `test-1k` — Regime 2 (Predicted) | 1,400 | 99.98 / 99.65 / 99.97 / 100.00 / 100.00% | 99.07% / 98.81% | 98.92% | **95.14% ± 1.13%** (`-1.07 pp`) |
| `test-1k` — Noise (`std=0.10`) | 1,400 | 99.08 / 98.07 / 58.80 / 99.28 / 99.99% | 92.48% / 91.04% | 92.32% | **75.00% ± 2.27%** (`-21.21 pp`) |
| `RAVEN-10k` — Regime 1 (XML GT) | 14,000 | — | 99.96% / 99.94% | 99.93% | **98.04% ± 0.23%** |
| `RAVEN-10k` — Regime 2 (Predicted) | 14,000 | 100.00 / 99.74 / 100.00 / 100.00 / 100.00% | 99.92% / 99.88% | 99.89% | **97.85% ± 0.24%** (`-0.19 pp`) |

- **Hardest attribute:** `Size` (`99.74%` on `RAVEN-10k`, 875 errors across 224k panels, 853 being `0.7 → 0.6` inside `in_distribute_four_out_center_single`, `AttrAcc = 99.63%`).
- **Hardest rule:** `Arithmetic` (`F1 = 99.75%` Regime 2 on `RAVEN-10k`, `97.92%` on `test-1k`), vs `Constant` (`99.98%`) and `Distribute_Three` (`99.97%`).
- **Hardest configs:** `distribute_nine` (`93.55%`) and `distribute_four` (`95.35%`) due to `Uniformity=False` panels collapsing to `MIXED_TOKEN` when `Constant` leaves entity-level colors/shapes heterogeneous.
- **Error propagation (`RAVEN-10k`):** `0-err` problems (`n=13,083`) reach **98.31%** solve acc; `>=1-err` problems (`n=917`) still reach **91.28%**.

---

## 4. What We Would Do Given More Time (and How)

- **Slot-level object perception (closing the `~2%` `MIXED_TOKEN` ceiling):** Replace panel-level `MIXED_TOKEN` pooling with RoIAlign / fixed grid-cell crops per active slot in `PerceptionNet` so `TransformerReasoner` attends over per-entity `(type, size, color)` tuples when `Uniformity=False`.
- **Noisy-attribute training for `TransformerReasoner`:** Sample input attribute perturbations from the `PerceptionNet` validation confusion matrix during Transformer training to reduce exposure bias under pixel noise.
- **Structural `Number`–`Position` coupling:** Add a soft cardinality regularizer `||sum(sigmoid(pos_logits)) - (number + 1)||` and normalized `pos_score / slots_count` scaling in `solve_batch` so 9-slot errors cannot overwhelm scalar evidence.
- **OOD generalization:** Evaluate trained models on `Attributeless-I-RAVEN` / `I-RAVEN-Mesh` to test unseen attribute combinations.

---

## 5. AI Ethics & Societal Impact

- **Avoiding IQ anthropomorphism:** High accuracy (`97.85%`) reflects statistical pattern recovery on clean synthetic geometry, not general human intelligence or reasoning transfer.
- **Benchmark integrity & shortcuts:** Original RAVEN allowed candidate-frequency shortcuts; using I-RAVEN and masking candidates inside `TransformerReasoner` avoids inflated scores from spurious dataset artifacts.
- **Transparency & compute:** Separating symbolic perception from rule inference aids debugging (localizing `Size` vs `Arithmetic` errors), while using a compact 802k-param Transformer avoids oversized black-box models.

---

## 6. Reproducible Setup & Execution

Tested on **Python `3.12.3`** (Linux, CUDA RTX 4050; runs on CPU as well). Always run scripts from the repository root using `python -m`.

```bash
# 1. Environment setup
python3.12 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# 2. Generate datasets (create data/ first)
mkdir -p data
cd I-RAVEN
python main.py --save-dir ../data/test-1k --seed 42 --num-samples 1000
python main.py --save-dir ../data/RAVEN-10k --seed 42 --num-samples 10000
cd ..

# 3. Train Stage 1 (Perception) & Stage 2 (Transformer)
python -m student_solutions.training.train_perception --data-dir data/RAVEN-10k --epochs 6 --batch-size 16 --tag all_raven10k
python -m student_solutions.training.train_transformer --data-dir data/RAVEN-10k --epochs 60 --batch-size 512 --tag all_raven10k

# 4. Evaluate on test set, run visual demo, and run tests
python -m student_solutions.evaluation.eval_pipeline \
  --data-dir data/RAVEN-10k --split test --batch-size 64 \
  --perception-ckpt student_solutions/checkpoints/perception_resnet18_all_raven10k.pt \
  --reasoner-ckpt student_solutions/checkpoints/reasoner_transformer_all_raven10k.pt \
  --save-cm-dir results/raven10k --save-json results/eval_raven10k.json

python -m student_solutions.evaluation.demo \
  --data-dir data/test-1k --split test \
  --perception-ckpt student_solutions/checkpoints/perception_resnet18_all_test1k.pt \
  --reasoner-ckpt student_solutions/checkpoints/reasoner_transformer_all_test1k.pt \
  --save-dir results/demo

PYTHONPATH=I-RAVEN python -m pytest student_solutions/tests/ I-RAVEN/tests/
```

---

## 7. AI-Assisted Development Disclosure

AI-based coding assistants were used during development to help structure the PyTorch datasets, `PerceptionNet` / `TransformerReasoner` training and evaluation scripts, unit tests, and documentation formatting. All architecture choices, data invariants, hyperparameters, test verification, and result analyses were reviewed and validated directly by the author.
