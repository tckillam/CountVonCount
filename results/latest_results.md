# Latest results — NTP baseline vs CountVonCount

`latest/` replaced `final/`: the numbers below are the current evaluation outputs, not a frozen
"final" claim. All prior rounds live in `results/{ntp,cvc}/history/<commit>/` (see `results/README.md`).

## Counting scale-up (2026-11-27) — current

200 training episodes per task (button/bowl/pepper), best-validation checkpoints (`.best`),
`pair=self` (the model is shown the episode's own demo as the task spec), two training seeds per
model. CVC trained with recipe-v2 context/history dropout (0.15/0.15), gradient clipping, and
best-checkpoint selection; NTP trained on the identical data with `--memory none`. Evals use the
image-free `cvc_v3` sets; the checkpoint's stored lag/memory are read automatically.

### ID one-shot val — variants 71–75 / 61–65 / 51–55 (50 episodes)

| Task (lag) | NTP r1 | NTP r2 | CVC r1 | CVC r2 |
|---|---|---|---|---|
| Button (25) | 40% (n=3: **0/30**) | 40% (n=3: **0/30**) | **100%** (n=3: **30/30**) | **100%** (n=3: **30/30**) |
| Bowl (25) | 58% (n=3: 13/30) | 68% (n=3: 16/30) | **86%** (n=3: 24/30) | **100%** (n=3: 30/30) |
| Pepper (25) | 50% (n=3: 1/20) | **92%** (n=3: 17/20) | 56% (n=3: 12/20) | 72% (n=3: 16/20) |

### OOD — unseen counts n = 2, 4, 5 (variants 76–80 / 66–70 / 56–60; 10 episodes)

| Task (lag) | NTP r1 | NTP r2 | CVC r1 | CVC r2 |
|---|---|---|---|---|
| Button (25) | 0% | 0% | 0% | 0% |
| Bowl (25) | 30% | 40% | 0% | 0% |
| Pepper (25) | 20% | **60%** | 40% | 40% |

**Reading**: the thesis result holds on ID counting — button n=3: NTP 0/30 in both replicas
(count error +3.6, press loop) vs CVC 30/30 in both (error 0.0); bowl n=3: NTP 13–16/30 vs
CVC 24–30/30. Pepper is the exception (NTP r2 92% ID / 60% OOD vs CVC r2 72% / 40%; r1 roughly a
wash), with large seed variance. OOD is a generalization ceiling for both: button 0% everywhere;
bowl CVC 0% vs NTP 30/40%. The count-error signs (CVC stops early, NTP loops) show the memory
breaks the press loop but does not extrapolate to unseen counts.

Raw per-episode records: `results/cvc/latest/evals3_*.json` (24 files).

## Previous round — wave 1, 50-episode 1:1 datasets (2026-11-26)

Archived at `results/cvc/history/401c484/` (12 CVC eval JSONs + `results.md`); the baseline's
published pair=self / pair=task numbers are in `results/ntp/latest/`.
