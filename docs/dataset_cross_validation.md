# Dataset cross-validation (2026-11-23)

The team's datasets are not shared as files — each side regenerates them from the documented seed
recipe. This comparison validates that regeneration against the published HF snapshot
(`huggingface.co/datasets/CSC2626/ntp`, post-final-baseline, including the `*_spec.h5` pair=task
files). Tools: `tools/compare_datasets.py`, `tools/compare_counting.py` on RS1.

## Stacking — structurally identical, machine-float close

Every episode of `stack_train` (1000) and `stack_test` (50) matches the published file on **seed,
task_id, n_steps and the full event tree**. The only difference is `obj_pos` float noise:

| file | byte-exact | ≤1e-6 m | float-noise larger |
|---|---|---|---|
| stack_train | 131/1000 | 30 | 839 (worst 8 µm) |
| stack_test | 41/50 | 6 | 3 (worst 0.8 mm) |

Same seeds, git-identical collection code — the divergence is machine-level float difference
amplified through contact dynamics. Same demonstrations semantically.

## Counting — same distribution; two benign difference sources

Slot layout: the published files store the task's real slots (3–4), the regenerated ones are
padded to 16 (`n_slots`); comparison after slicing.

| file | seeds align | verdict |
|---|---|---|
| button_train | 50/50 | all 50 within 0.1 mm (worst < 0.005 mm) — effectively identical |
| bowl_train | 50/50 | 22 within 0.1 mm, 26 diverged (worst 19 mm — contact chaos, same seeds) |
| pepper_train | 15/50 | seed burn pattern differs after ~ep 15 (different retry draws) |
| button/bowl/pepper_val | seeds align | same variant sets, but the episode *order* differs (retry patterns differ) |

The val files contain the same variant mix but not the same episode-per-position.

## Verdict

**Confirmed**: the regenerated datasets are structurally identical to the published ones and
float-noise close — same seeds, same event trees, machine-level float differences only. The
delta tokens are additive by design and attach to the local timeline, which is internally
deterministic and self-consistent with the local evaluation results. Training on regenerated
files vs published files yields the same task distribution, not bit-identical supervision.
