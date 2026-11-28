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

Five experiments: E1 dropout A/B, E3 teacher-forced shortcut test, E7 memory-component ablation, E4 component ↔ counting, E6 `pair=task` + adversarial. Protocol: `docs/ablation_plan.md`; raw artifacts: `/mnt/data/ramy/cvc/ablations/` on RS1. **TBD** = artifact not yet written. All `.best` checkpoints, two seeds, `pair=self` unless stated.

### E1 — context/history dropout 0.15/0.15 vs 0/0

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

**Dropout helps** on average (decisive on button r1 and sorting, +16/+24 pp on pepper ID) with large seed variance; OOD unseen counts stay a ceiling for both arms.

### E3 — teacher-forced shortcut signature (r1 / r2)

| Task | `no_memory` prog, drop → nodrop | `spec_from_other_ep` obj, drop → nodrop | NTP ref spec-swap obj |
|---|---|---|---|
| Button | 94/94 → 79/58% | 100/100 → 100/100% | 100% |
| Bowl | 97/96 → 54/54% | 100/100 → 100/100% | 100% |
| Pepper | 95/95 → 61/61% | 100/100 → 100/100% | 100% |
| Stacking | 100/100 → 60/75% | 65/71 → 67/69% | 65% |
| Sorting | 100/100 → 64/78% | 60/57 → 67/65% | 48% |

**No-dropout CVC leans far more on memory** (54–79% vs 94–100% `no_memory` program accuracy). The NTP reference has no memory, so `no_memory` is not applicable to it.

### E7 — which memory component carries the signal (teacher-forced)

`acc/prog` with one component zeroed at inference, r1 / r2 of the recipe-v2 CVC models; lower = more reliance. `−lag deltas` = rolling `D(t−L,t)` pairs, `−API-call deltas` = per-call album pairs.

| Task | `full` | `−history` | `−lag deltas` | `−API-call deltas` | `−all memory` |
|---|---|---|---|---|---|
| Button | 100/100 | 100/100 | 100/99 | **98/96** | 94/94 |
| Bowl | 99/100 | 98/100 | 98/100 | **97/99** | 97/96 |
| Pepper | 98/99 | 97/99 | 98/99 | **94/96** | 95/95 |
| Stacking | 100/100 | 100/100 | 100/100 | 100/100 | 100/100 |
| Sorting | 100/100 | 100/100 | 100/100 | 100/100 | 100/100 |

**Per-API-call album deltas carry the count signal** (2–4 pp drop vs ≤1 pp for lag pairs or history). Stacking/sorting are saturated teacher-forced, so no component is isolated there. Zeroing at inference is out-of-distribution: these are reliance measures, not causal effects.

per-API-call album deltas are the component the recipe-v2 counting models rely on most for teacher-forced next-step decisions. Attributing closed-loop success to them needs another ablation test where we mask each component during rollout.

### E4 — component ↔ counting (r1 / r2)

| Task / arm | `full` prog | `−history` | `−deltas` | `−states` | ID n=3 | OOD n≥4 | cross-analysis |
|---|---|---|---|---|---|---|---|
| Button drop | 100/100 | 100/100 | 95/88 | 100/100 | 100/100% | 0/0% | no TF link |
| Button nodrop | 100/100 | 99/99 | 92/92 | 77/60 | 0/100% | 0/0% | no TF link |
| Bowl drop | 99/100 | 98/100 | 100/100 | 99/100 | 80/100% | 0/0% | no TF link |
| Bowl nodrop | 100/100 | 96/96 | 87/88 | 78/72 | 97/100% | 0/0% | no TF link |
| Pepper drop | 98/99 | 97/99 | 88/97 | 93/97 | 60/80% | 0/0% | no TF link |
| Pepper nodrop | 98/98 | 96/92 | 94/92 | 61/61 | 90/80% | 0/0% | no TF link |

`−states` separates the arms on button/pepper `nodrop`. E4 (`e4_analysis.md`) is complete: component ablations stay high teacher-forced while closed-loop OOD n≥4 is 0% for every arm, so the OOD ceiling is an execution/generalization limit, not a missing memory representation.

### E6a — `pair=task` (spec demo from the training file), ID val50

| Task | Model | `pair=self` r1 / r2 | `pair=task` r1 / r2 |
|---|---|---|---|
| Button | NTP | 40 / 40% | 38 / 40% |
| Button | CVC | 100 / 100% | 100 / 98% |
| Bowl | NTP | **58 / 68%** | 6 / 6% |
| Bowl | CVC | **86 / 100%** | 32 / 46% |
| Pepper | NTP | **50 / 92%** | 12 / 2% |
| Pepper | CVC | 56 / 72% | 64 / 56% |

Button is invariant to the spec demo; bowl and pepper NTP and bowl CVC collapse, indicating episode-specific information in those demonstrations.

### E6b — eval-time adversarial forces (`p=0` vs `p=0.25`, 50 episodes)

| Task | Model | `p=0` | `p=0.25` | disturbances (`p=0.25`) |
|---|---|---|---|---|
| Stacking | CVC r1 | 64% | 40% | 46 |
| Stacking | CVC r2 | 80% | 44% | 44 |
| Stacking | NTP | 96% | 42% | 48 |
| Sorting | CVC r1 | 14% | 4% | 46 |
| Sorting | CVC r2 | 34% | 14% | 46 |
| Sorting | NTP | 84% | 2% | 53 |
