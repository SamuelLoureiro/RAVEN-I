# Planification — *Learning Symbolic Representation with RAVEN-I*

> Module IAS (ENIB) · **3 semaines** : du 16/11 au 06/12/2026

## 1. Objectif

À partir des **seules images** d'une matrice RAVEN-I (3×3, dernière case manquante, 8 candidats) :

1. **extraire les attributs** de chaque case : *Number, Position, Type, Size, Color* ;
2. **inférer les règles** sur chaque attribut : *Constant, Progression, Arithmetic, Distribute_Three* ;
3. **choisir la bonne réponse** (0–7).

Supervision : les fichiers `.xml` (attributs et règles vérité terrain). Split imposé : **60 / 20 / 20**.

## 2. Organisation & Architecture Retenue

Après accord avec l'enseignant pour concentrer le module de raisonnement sur **un seul modèle appris**, le pipeline final suit une **architecture neuro-symbolique en 2 étapes** :

* **Étape 1 — Perception (`PerceptionNet` — ResNet-18 1 canal) :** extraction des attributs (*Type, Size, Color, Number, Position multi-label 9 slots, Uniform*) à partir des images `(1, 160, 160)` sur l'ensemble des 7 configurations spatiales.
* **Étape 2 — Raisonnement (`TransformerReasoner` — Masked 3×3 Grid Transformer) :** unique modèle de raisonnement retenu ; prédit les règles par ligne et la distribution de la case manquante `(2, 2)` sans observer les candidats (prévention du *candidate shortcutting*), puis score les 8 candidats.
* **Protocole commun :**
  * même seed (`--seed 42`) et **même split 60 / 20 / 20** (`test-1k` pour le prototypage, `RAVEN-10k` pour l'entraînement et l'évaluation finale) ;
  * mêmes métriques : accuracy et Macro-F1 des attributs, `SlotAcc`/`SlotF1`/`PanelExact` de position, accuracy/Macro-F1/`JointAcc` des règles, matrices de confusions, accuracy de résolution (`± IC 95%`), analyse de propagation d'erreurs et stress test sous bruit gaussien.

## 3. Planning

### Semaine 1 (16/11 → 22/11) : données et compréhension
- Environnement (`requirements.txt`), génération de `test-1k` puis `RAVEN-10k` (`--seed 42`).
- Notebook `notebooks/exploration.ipynb` : grille 3×3 + 8 candidats, décodage de `meta_matrix`, `meta_target`, `meta_answer_mods` et XML (règles par **lignes uniquement**).
- Vérification de cohérence `.npz` ↔ `.xml` sur **7 000 / 7 000** problèmes, statistiques et vérification du split 60/20/20.

### Semaine 2 (23/11 → 29/11) : perception et raisonnement Transformer
- Perception sur `center_single` puis extension aux 7 configurations (`AdaptiveAvgPool2d((3, 3))`, 2 composants, masques `position` et flags `uniform`).
- Conception et entraînement du `TransformerReasoner` (Masked 3×3 Grid Modeling + augmentation par permutation des 3 lignes `3! = 6`).

### Semaine 3 (30/11 → 06/12) : généralisation, évaluation finale et rendu
- Extension complète de `PerceptionNet` + `TransformerReasoner` aux 7 configurations sur `test-1k` et `RAVEN-10k`.
- Évaluation finale sur le `test` set (`results/eval_test1k.json`, `results/eval_test1k_noise010.json`, `results/eval_raven10k.json`).
- Script de démonstration visuelle (`demo.py`), tests unitaires (`pytest`), analyse d'erreurs et `README.md`.

## 4. Résultats Finaux (Test Set — `TransformerReasoner`)

| Régime / Dataset | `n` | Attr. Scalaires (Type/Size/Color/Num) | Position (`SlotAcc` / `SlotF1` / `Exact`) | `RuleAcc` / `RuleF1` | `JointAcc` | Résolution (hasard = 12,5 %) |
|---|---:|---|---|---|---|---|
| **`test-1k` — XML GT (Regime 1)** | 1 400 | — | — | 99,41% / 99,15% | 99,26% | **96,21% ± 1,00%** |
| **`test-1k` — ResNet-18 Pred (Regime 2)** | 1 400 | 99,98 / 99,65 / 99,97 / 100,00% | 100,00 / 100,00 / 100,00% | 99,07% / 98,81% | 98,92% | **95,14% ± 1,13%** (-1,07 pp) |
| **`test-1k` — Bruit gaussien `std=0,10`** | 1 400 | 99,08 / 98,07 / 58,80 / 99,28% | 99,99 / 99,99 / 99,92% | 92,48% / 91,04% | 92,32% | **75,00% ± 2,27%** (-21,21 pp) |
| **`RAVEN-10k` — XML GT (Regime 1)** | 14 000 | — | — | 99,96% / 99,94% | 99,93% | **98,04% ± 0,23%** |
| **`RAVEN-10k` — ResNet-18 Pred (Regime 2)** | 14 000 | 100,00 / 99,74 / 100,00 / 100,00% | 100,00 / 100,00 / 100,00% | 99,92% / 99,88% | 99,89% | **97,85% ± 0,24%** (-0,19 pp) |

**Synthèse de l'analyse d'erreurs (`RAVEN-10k`, `n=14 000`) :**
- **Attribut et configuration les plus difficiles en perception :** `Size` (`99,74%`, `875` erreurs sur `224 000` panneaux, dont `853` confusions `0.7 → 0.6`) concentrées dans `in_distribute_four_out_center_single` (`99,63%`).
- **Règle la plus difficile :** `Arithmetic` (`F1 = 99,75%` en Regime 2 sur `RAVEN-10k`, `97,92%` sur `test-1k`).
- **Configurations les plus difficiles en résolution :** `distribute_nine` (`93,55%`) et `distribute_four` (`95,35%`), principalement lorsque `Uniformity=False` sur une règle `Constant` (représentation par `MIXED_TOKEN` au niveau panneau).
- **Propagation d'erreurs (`RAVEN-10k`) :** sur `13 083` problèmes sans erreur de perception (`0-err`), résolution à **98,31%** ; sur `917` problèmes avec `≥1` erreur de perception, résolution à **91,28%** (chute globale de seulement `-0,19 pp`).

## 5. Rendu

- **Code** : génération (`I-RAVEN/`), exploration (`notebooks/exploration.ipynb`), modèles (`perception.py`, `transformer_reasoner.py`), entraînement (`train_perception.py`, `train_transformer.py`), évaluation & démo (`metrics.py`, `eval_pipeline.py`, `demo.py`), tests (`student_solutions/tests/`).
- **README (`README.md`, ≤ 2 pages)** : auteur, implémentation, variantes, perspectives avec *« comment »*, installation/exécution reproductible, éthique et **déclaration d'utilisation d'IA**.
- **Soutenance** : résultats quantitatifs (`results/`), analyse d'erreurs, limites, éthique et démonstration visuelle (`results/demo/`).
