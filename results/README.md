# Results — latest and historical

The `latest/` directories hold the current evaluation outputs; everything else is in a subdirectory
named after the commit that best corresponds to the code state when those evaluations were produced.

## `results/ntp/latest/` — published baseline NTP rollouts (2026-11-22/23)

| Directory | Commit | Contents |
|---|---|---|
| `latest/` | `907bc86` | Final pair=self + pair=task rollouts (JSON + logs). Sorting pair=self is a mean over 3 seeds (`_s1`/`_s2`). |
| `history/591b01f/` | `591b01f` (2026-11-20) | Original runs before the zero-step call fix. |
| `history/78608b6/` | `78608b6` (2026-11-22) | Stacking/sorting re-runs after dropping zero-step calls from the training data. |
| `history/907bc86/` | `907bc86` (2026-11-23) | The failed sorting pair=task attempt with different objects (3 seeds). |
| `history/f1e78c1/` | `f1e78c1` (2026-11-23) | Job logs (final/ptask/sort-fix runs, CPU temperatures). |

## `results/cvc/latest/` — counting scale-up, corrected (2026-11-27)

24 `evals3_*.json` files: 200 train episodes per task, best-validation checkpoints, `pair=self`,
image-free `cvc_v3` eval sets, 3 tasks × {NTP, CVC} × 2 seeds × {50-episode ID val, 10-episode OOD}.
Summarised in `results/latest_results.md`.

| Directory | Commit | Contents |
|---|---|---|
| `history/9d9d4a6/` | `9d9d4a6` (2026-11-23) | First-generation CVC evals (pre-`8d023ac`); the 0%-artifact era for NTP, valid for CVC. |
| `history/d10cf40/` | `d10cf40` (2026-11-23) | Post-fix NTP counting re-runs (button 50/40%, bowl 30/30%, pepper 20/10%). |
| `history/401c484/` | `401c484` (2026-11-26) | Wave-1 CVC evals on the 50-episode 1:1 datasets (12 JSONs) + their results table (`results.md`). |
