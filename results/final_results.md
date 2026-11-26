# Final results — baseline NTP vs CountVonCount

Closed-loop rollout success, `pair=self` (the model is shown the episode's own demo as the task
spec), two training seeds (r1 / r2) per model. CVC is evaluated on the new 1:1 datasets (built
from the baseline's episodes — see `docs/datasets.md`); the baseline numbers are the published
snapshot, reproduced exactly through our harness. Eval sets: counting 10 one-shot val episodes
(ID variants), stacking 50, sorting 100, cleanup 50.

## Baseline NTP (published snapshot)

| Task | pair=self | pair=task |
|---|---|---|
| Stacking | **96%** (48/50) | 100% |
| Sorting | **84%** (3 seeds) | 75% |
| Cleanup | **100%** | 94% |
| Button | 30% (n=1: 75%, n=3: 0%) | 40% |
| Bowl | 40% (n=1: 50%, n=3: 33%) | 30% |
| Pepper | 40% (n=1: 100%, n=2,3: 0%) | 30% |

## CountVonCount (this effort, 1:1 datasets)

| Task | seed 0 (r1) | seed 1 (r2) |
|---|---|---|
| Stacking (lag 15) | 64% | 80% |
| Sorting (lag 15) | 12% | 21% |
| Cleanup (lag 15) | **98%** | **100%** |
| Button (lag 25) | 70% (n=1: 4/4, n=3: 3/6) | 50% (n=1: 2/4, n=3: 3/6) |
| Bowl (lag 25) | 40% (n=1: 1/4, n=3: 3/6) | 40% (n=1: 1/4, n=3: 3/6) |
| Pepper (lag 25) | 0% (all n) | 40% (n=1: 3/4, n=2: 1/2, n=3: 0/4) |

Raw per-episode records: `results/cvc/evals2_*.json` (CVC) and `results/ntp/final/rollout_*.json`
(baseline). The counting val sets are the one-shot ID-variant collections (never-trained
configurations, two demos each); the true unseen-count OOD variants (76–80 / 66–70 / 56–60) are
defined in `datasets/memory_tasks.py` but not yet collected.
