# Dataset cross-validation: ours vs Theo's HF snapshot (2026-11-23)

Comparison of our cvc_v1/raw datasets against Theo's published files
(`huggingface.co/datasets/CSC2626/ntp`, post-final-baseline snapshot, including the new
`*_spec.h5` pair=task files). Tools: `tools/compare_datasets.py`, `tools/compare_counting.py`.

## Stacking — structurally identical, machine-float close

Every episode of `stack_train` (1000) and `stack_test` (50) matches his on **seed, task_id,
n_steps and the full event tree** (names, spans). The only difference is `obj_pos` float noise:

| file | byte-exact | ≤1e-6 m | float-noise larger |
|---|---|---|---|
| stack_train | 131/1000 | 30 | 839 (worst 8 µm) |
| stack_test | 41/50 | 6 | 3 (worst 0.8 mm) |

Same seeds, same expert code (git-identical branches) — the divergence is machine-level float
differences amplified through contact dynamics. Same demonstrations semantically.

## Counting — same distribution; two benign difference sources

Slot layout: his files store the task's real slots (3–4), ours are padded to 16 (`n_slots`);
comparison after slicing.

| file | seeds align | verdict |
|---|---|---|
| button_train | 50/50 | all 50 within 0.1 mm (worst < 0.005 mm) — effectively identical |
| bowl_train | 50/50 | 22 within 0.1 mm, 26 diverged (worst 19 mm — contact chaos, same seeds) |
| pepper_train | 15/50 | seed burn pattern differs after ~ep 15 (different retry draws) |
| button/bowl/pepper_val | seeds align | same variant sets, but the episode *order* differs (our burn pattern ≠ his; e.g. button val: ours n=[1,1,3,1,3,...] vs his [1,1,3,3,1,...]) |

So the val files contain the same variant mix but not the same episode-per-position.

## Verdict on the assumption "identical or very close apart from the delta tokens"

**Confirmed for stacking and button-train** (float-noise close, structure identical). For
bowl/pepper and the counting val sets: same distribution and variant mix, but not
episode-identical — the differences are collection-machine float noise and retry (burn) order,
not structural. The delta tokens (ours only, by design) are unaffected by any of this: they
attach to our timeline, which is internally deterministic and self-consistent with our evals.

Consequence: training on our files vs his yields the same task distribution but not
bit-identical supervision; our cvc_v1 datasets are the canonical pair for *our* benchmark
results (and vice versa for his).
