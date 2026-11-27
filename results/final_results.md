# Final results — baseline NTP vs CountVonCount

Closed-loop rollout success. CVC is evaluated on datasets built from the baseline's episodes
(see `docs/datasets.md`). Counting eval sets are the one-shot ID-variant collections (never-trained
configurations, two demos each); stacking 50 / sorting 100 / cleanup 50 episodes.

## `pair=self` — the model is shown the episode's own demo as the task spec

| Task (lag) | Baseline NTP | CVC r1 | CVC r2 |
|---|---|---|---|
| Stacking (15) | **96%** | 64% | 80% |
| Sorting (15) | **84%**¹ | 12% | 21% |
| Cleanup (15) | **100%** | 98% | 100% |
| Button (25) | 30% (n=1: 75%, n=3: 0%) | 70% (n=1: 4/4, n=3: 3/6) | 50% (n=1: 2/4, n=3: 3/6) |
| Bowl (25) | 40% (n=1: 50%, n=3: 33%) | 40% (n=1: 1/4, n=3: 3/6) | 40% (n=1: 1/4, n=3: 3/6) |
| Pepper (25) | 40% (n=1: 100%, n=2,3: 0%) | 0% (all n) | 40% (n=1: 3/4, n=2: 1/2, n=3: 0/4) |

¹ mean over 3 seeds. CVC: one seed per column.

## `pair=task` — spec from a different demo of the same task instance (not evaluated for CVC)

| Task | Baseline NTP | CVC |
|---|---|---|
| Stacking | **100%** | — |
| Sorting | **75%** | — |
| Cleanup | **94%** | — |
| Button | 40% | — |
| Bowl | 30% | — |
| Pepper | 30% | — |

Raw per-episode records: `results/cvc/final/evals2_*.json` (CVC), `results/ntp/final/rollout_*.json`
(baseline). Superseded eval generations live in `results/cvc/history/<commit>/`, named by the code
state when they were recorded (`9d9d4a6` = the first-generation CVC evals, pre-`8d023ac`;
`d10cf40` = the post-fix NTP re-runs).
