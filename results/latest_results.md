# Latest results — NTP baseline vs CountVonCount

These are the latest results, prior rounds live in `results/{ntp,cvc}/history/<commit>/`
(`results/README.md`). Best-validation checkpoints (`.best`), `pair=self`, fixed lags (counting 25,
stacking/sorting/cleanup 15). Success is closed-loop task success.

## Headline — all six tasks, In distribution evaluation

| Task | NTP r1 / r2 | CVC r1 / r2 |
|---|---|---|
| Button | 40 / 40% | **100 / 100%** |
| Bowl | 58 / 68% | 86 / **100%** |
| Pepper | 50 / **92%** | 56 / 72% |
| Stacking | 96% / NA | 90 / 86% |
| Sorting | 84% / NA | 76 / **86%** |
| Cleanup | 100% / NA | **100 / 100%** |

- Counting: 50 ID-val episodes; NTP and CVC trained on identical 200-episode datasets, two seeds
  each.
- Stacking/sorting/cleanup: CVC trained on `cvc_v2`, 50 test episodes, two seeds; NTP figures
  are the published baselines (single seed; sorting is a 3-seed mean).

#### OOD — unseen counts n = 2 / 4 / 5 (10 episodes, counting only):

| Task | NTP r1 / r2 | CVC r1 / r2 |
|---|---|---|
| Button | 0 / 0% | 0 / 0% |
| Bowl | 30 / 40% | 0 / 0% |
| Pepper | 20 / **60%** | 40 / 40% |

**Reading**: CVC wins decisively on ID counting (button n=3: 0/30 NTP vs 30/30 CVC) and is equivalent to NTP on the stacking/sorting. Pepper and unseen-count OOD remain weak for both architectures.

Raw records: `results/cvc/latest/evals3_*.json`.

## Ablation study

Six studies: dropout A/B, teacher-forced shortcut test, memory-component test, component ↔ counting, pairing + adversarial, trained single-component memory.
Protocol: `docs/ablation_plan.md`; raw artifacts: `/mnt/data/ramy/cvc/ablations/` and `/mnt/data/ramy/cvc/memory_components/` on RS1.
All `.best` checkpoints, two seeds, `pair=self` unless stated.

### Dropout A/B (0.15/0.15 vs 0/0)

Counting (ID val50 / OOD 10 eps):

| Task / split | CVC drop r1 / r2 | CVC nodrop r1 / r2 |
|---|---|---|
| Button ID | **100 / 100%** | 0 / 100% |
| Button OOD | 0 / 0% | 0 / 0% |
| Bowl ID | 86 / 100% | 98 / 100% |
| Bowl OOD | 0 / 0% | 0 / 0% |
| Pepper ID | **56 / 72%** | 40 / 48% |
| Pepper OOD | **40 / 40%** | 20 / 20% |

Stacking/sorting (50 test eps):

| Task | CVC drop r1 / r2 | CVC nodrop r1 / r2 |
|---|---|---|
| Stacking | **90 / 86%** | 70 / 86% |
| Sorting | **76 / 86%** | 2 / 44% |

**Conclusion**: dropout is the main win — decisive on sorting, pepper and button r1; only bowl r1 regresses, and seed variance is large.

### Teacher-forced shortcut test

| Task | `no_memory` prog, drop → nodrop | `spec_from_other_ep` obj, drop → nodrop | NTP ref spec-swap obj |
|---|---|---|---|
| Button | 94/94 → 79/58% | 100/100 → 100/100% | 100% |
| Bowl | 97/96 → 54/54% | 100/100 → 100/100% | 100% |
| Pepper | 95/95 → 61/61% | 100/100 → 100/100% | 100% |
| Stacking | 100/100 → 60/75% | 65/71 → 67/69% | 65% |
| Sorting | 100/100 → 64/78% | 60/57 → 67/65% | 48% |

**Conclusion**: without dropout the model depends on memory (54–79% vs 94–100% program accuracy when memory is removed); dropout breaks that shortcut.

### Memory-component test (teacher-forced)

`acc/prog` with one component zeroed at inference, r1 / r2 of the recipe-v2 CVC models; lower = more reliance. `−lag deltas` = rolling `D(t−L,t)` pairs, `−API-call deltas` = per-call album pairs.

| Task | `full` | `−history` | `−lag deltas` | `−API-call deltas` | `−all memory` |
|---|---|---|---|---|---|
| Button | 100/100 | 100/100 | 100/99 | **98/96** | 94/94 |
| Bowl | 99/100 | 98/100 | 98/100 | **97/99** | 97/96 |
| Pepper | 98/99 | 97/99 | 98/99 | **94/96** | 95/95 |
| Stacking | 100/100 | 100/100 | 100/100 | 100/100 | 100/100 |
| Sorting | 100/100 | 100/100 | 100/100 | 100/100 | 100/100 |

**Conclusion**: per-API-call album deltas are the most-used component on counting (2–4 pp drop); lag deltas and program history are nearly redundant.

### Component ↔ counting

| Task / arm | `full` prog | `−history` | `−deltas` | `−states` | ID n=3 | OOD n≥4 | cross-analysis |
|---|---|---|---|---|---|---|---|
| Button drop | 100/100 | 100/100 | 95/88 | 100/100 | 100/100% | 0/0% | no TF link |
| Button nodrop | 100/100 | 99/99 | 92/92 | 77/60 | 0/100% | 0/0% | no TF link |
| Bowl drop | 99/100 | 98/100 | 100/100 | 99/100 | 80/100% | 0/0% | no TF link |
| Bowl nodrop | 100/100 | 96/96 | 87/88 | 78/72 | 97/100% | 0/0% | no TF link |
| Pepper drop | 98/99 | 97/99 | 88/97 | 93/97 | 60/80% | 0/0% | no TF link |
| Pepper nodrop | 98/98 | 96/92 | 94/92 | 61/61 | 90/80% | 0/0% | no TF link |

**Conclusion**: component ablations stay high teacher-forced while closed-loop OOD n≥4 is 0% for every arm — the unseen-count ceiling is an execution/generalization limit, not a missing memory representation.

### Pairing — `pair=task` (spec demo from the training file), ID val50

| Task | Model | `pair=self` r1 / r2 | `pair=task` r1 / r2 |
|---|---|---|---|
| Button | NTP | 40 / 40% | 38 / 40% |
| Button | CVC | 100 / 100% | 100 / 98% |
| Bowl | NTP | **58 / 68%** | 6 / 6% |
| Bowl | CVC | **86 / 100%** | 32 / 46% |
| Pepper | NTP | **50 / 92%** | 12 / 2% |
| Pepper | CVC | 56 / 72% | 64 / 56% |

**Conclusion**: button is invariant to the demo, but bowl/pepper collapse when the spec comes from another episode — those demonstrations carry episode-specific information.

### Adversarial forces (`p=0` vs `p=0.25`, 50 episodes)

| Task | Model | `p=0` | `p=0.25` | disturbances (`p=0.25`) |
|---|---|---|---|---|
| Stacking | CVC r1 | 64% | 40% | 46 |
| Stacking | CVC r2 | 80% | 44% | 44 |
| Stacking | NTP | 96% | 42% | 48 |
| Sorting | CVC r1 | 14% | 4% | 46 |
| Sorting | CVC r2 | 34% | 14% | 46 |
| Sorting | NTP | 84% | 2% | 53 |

**Conclusion**: random forces roughly halve success for both architectures; memory gives no robustness advantage.

### Trained single-component memory (button + bowl)

Closed-loop success on ID val50 and the 10-episode OOD sets, two seeds, `.best` checkpoints, recipe-v2 dropout 0.15/0.15, fixed lag 25.
`all` = published full-memory CVC and `none` = published memory-less NTP, both existing controls on the same eval sets.
Raw artifacts: `results/cvc/latest/memory_component_ablation/mc_*.json`; assembled report: `results/cvc/latest/memory_component_ablation/e_memory_components.md`.

| Task | Arm | ID val50 r1 / r2 | n=3 r1 / r2 | OOD r1 / r2 |
|---|---|---|---|---|
| Button | states | 6 / 6% | 0 / 0% | 0 / 0% |
| Button | deltas | 42 / 98% | 47 / 97% | 0 / 10% |
| Button | history | **100 / 100%** | **100 / 100%** | 0 / 0% |
| Button | all (CVC) | **100 / 100%** | **100 / 100%** | 0 / 0% |
| Button | none (NTP) | 40 / 40% | 0 / 0% | 0 / 0% |
| Bowl | states | 64 / 38% | 40 / 20% | 40 / 30% |
| Bowl | deltas | 78 / 94% | 83 / 93% | 0 / 0% |
| Bowl | history | **100 / 100%** | **100 / 100%** | 10 / 0% |
| Bowl | all (CVC) | 86 / 100% | 80 / 100% | 0 / 0% |
| Bowl | none (NTP) | 58 / 68% | 43 / 53% | 30 / 40% |

**Conclusion**: program history alone is sufficient — 100% ID val50 on both tasks and both seeds, matching or beating full memory. Deltas alone are partially sufficient but noisy (button 42 / 98%); states alone fail the counting ambiguity (button 6%). The frozen DINOv3/DeltaTok stack is not needed for the ID counting win.
