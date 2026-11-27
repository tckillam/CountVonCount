# CVC checkpoint diagnosis (2026-11-26)

Scope: the wave-1 checkpoints (50-episode datasets). Corrected 200-episode scale-up results are in
`results/latest_results.md`; the shortcut finding below motivates `docs/ablation_plan.md`.

Why the wave-1 CVC models (`results/cvc/history/401c484/results.md`) fall behind the NTP baseline on sorting,
stacking and pepper. Everything here is **inference only**: no model was retrained and no code changed.

- Checkpoints: HF model repo `CSC2626/cvc` (`checkpoints/*_cvc_r{1,2}.pt`).
- Data: HF dataset repo `CSC2626/cvc` (`sort_test.h5`, `stack_test.h5`, `pepper_val.h5`). These are
  the same validation sets the checkpoints were monitored on, with their embedded delta tokens.
- NTP comparison: our pair=self checkpoints (`sort.pt`, `stack.pt`, `pepper.pt`).

## Summary

| Task | CVC r1 / r2 | NTP | Diagnosis |
|---|---|---|---|
| Sorting | 12% / 21% | 84% | Picks blocks out of demo order. Relies on memory instead of the demo to choose the next block |
| Stacking | 64% / 80% | 96% | Teacher-forced perfect; same memory reliance, so the drop is closed-loop |
| Pepper | 0% / 40% | 40% | r1: training loss spike in the final (saved) epoch; it loops `pick` → `pick` at the first step |
| Cleanup | 98% / 100% | 100% | Healthy |
| Button, bowl | 70/50%, 40/40% | 30%, 40% | Healthy; bowl lag is inconsistent between doc and README (see below) |

<span style="color:blue">The main finding is that **CVC uses the memory as a shortcut**. It learned to take decisions from the memory that
NTP takes from the state and the demo.</span> In closed loop, the memory is built from the model's own run, which
differs slightly from the expert's, and those decisions go wrong.

## Method

1. **Teacher-forced validation.** The validation samples were built exactly like training builds them
   (`build_samples` with `StateEvolutionMemory`, tokens from the file's own `delta_tokens`, the checkpoint's lag).
2. **Ablations.** The same samples were scored again with one input changed:

| Variant | What changes |
|---|---|
| `full` | nothing; this reproduces the checkpoint's stored `val/*` metrics exactly |
| `no_memory` | all 33 memory slots zeroed (valid bits included) |
| `no_history` | the 16 program-history slots zeroed |
| `no_deltas` | the 8 delta-token slots zeroed (3 rolling + 5 album) |
| `no_states` | the 9 state slots zeroed (cover, 3 rolling, 5 album) |
| `memory_from_other_ep` | memory taken from a random sample of a *different* episode |
| `spec_from_other_ep` | demo taken from a different episode of the same length (72% of sorting samples, 64% of stacking; the rest keep their own) |

A model that reads the demo should collapse under `spec_from_other_ep`. A model that does not need
memory for a decision should be unaffected by `no_memory` on that decision.

### Reproduce

`tools/diagnose_cvc.py` runs every table below. It takes about 2 minutes per task on a laptop GPU, and the
`spec_from_other_ep` / `memory_from_other_ep` picks are seeded (`--seed 0`).

```bash
hf download CSC2626/cvc --repo-type model --local-dir checkpoints/cvc
hf download CSC2626/cvc sort_test.h5 stack_test.h5 pepper_val.h5 --repo-type dataset --local-dir cvc
C=checkpoints/cvc/checkpoints
python tools/diagnose_cvc.py --ckpt $C/sort_cvc_r1.pt $C/sort_cvc_r2.pt --data cvc/sort_test.h5 \
  --lag 15 --ntp checkpoints/sort.pt --positions
python tools/diagnose_cvc.py --ckpt $C/stack_cvc_r1.pt $C/stack_cvc_r2.pt --data cvc/stack_test.h5 \
  --lag 15 --ntp checkpoints/stack.pt
python tools/diagnose_cvc.py --ckpt $C/pepper_cvc_r1.pt $C/pepper_cvc_r2.pt --data cvc/pepper_val.h5 \
  --lag 25 --ntp checkpoints/pepper.pt --first-step
```

The training curves (the epoch tables) come from each checkpoint's `extra["history"]`.

## Sorting

### Training curves

| Object-choice accuracy | Train | Val |
|---|---|---|
| NTP `sort.pt` | 99.0% | **99.1%** |
| CVC r1 | 98.2% | **91.7%** |
| CVC r2 | 99.4% | **96.3%** |

The CVC validation accuracy stays at this level for all 50 epochs, so more training would not have closed the gap.
Program, mode and EOP accuracy are 100% / 100% / 99.9%, and scope is 94–95% (NTP 93%). Only the object head is behind.

About 15 object choices are needed per episode, and the errors compound:

- NTP: 0.991¹⁵ ≈ 87%; it actually scored 88%.
- CVC: 0.917¹⁵ ≈ 27% and 0.963¹⁵ ≈ 57%; it actually scored 12% and 21%. Closed-loop errors add to this.

### Where the object errors are

| Calling program | n | CVC r1 | CVC r2 | NTP |
|---|---|---|---|---|
| `pick` (which block) | 1536 | **83.7%** | **92.9%** | 98.5% |
| `drop` (which bin) | 1533 | 99.7% | 99.7% | 99.5% |

| Object decision # in episode | CVC r1 | CVC r2 | NTP |
|---|---|---|---|
| 0–3 | 94.8% | 96.2% | 99.5% |
| 4–7 | 90.8% | 95.0% | 99.5% |
| 8–11 | 89.2% | 95.2% | 99.5% |
| 12–15 | 91.2% | 97.2% | 99.2% |
| 16–19 | 89.9% | 96.4% | 99.2% |
| 20–29 | 91.2% | 96.6% | 98.7% |

- The error rate is flat over the episode, so the 16-entry history filling up is **not** the cause.
- <span style="color:blue">In r1, 229 of 255 wrong objects (90%) are a block the demo picks **later**: the model skips ahead in the order.</span>
  Only 18 repeat an already-sorted block, and 8 name an object that isn't in the episode.

Sorting success does not depend on order (`ntp_env._check_success` checks all constraints at the end). A skip alone
is therefore recoverable. The episode fails when the model then loses track and never returns to the skipped block.
That matches the closed-loop failures: most episodes stop or run out of budget with blocks left over
(r1: 52 returned early, 13 hit the call budget, 10 hit max depth, 13 primitives timed out).

### What the object choice depends on

| Variant | CVC r1 prog / obj | CVC r2 prog / obj | NTP prog / obj |
|---|---|---|---|
| `full` | 100.0 / 91.7 | 100.0 / 96.3 | 100.0 / 99.0 |
| `no_memory` | 78.0 / 50.4 | 77.1 / 61.9 | — |
| `no_history` | 99.5 / 77.5 | 99.7 / 85.6 | — |
| `no_deltas` | 95.7 / 89.6 | 95.8 / 95.6 | — |
| `no_states` | 99.9 / 78.9 | 99.3 / 76.6 | — |
| `memory_from_other_ep` | 71.7 / 43.0 | 74.1 / 57.9 | — |
| `spec_from_other_ep` | 99.0 / 69.1 | 99.5 / 64.5 | 94.2 / **47.7** |

- <span style="color:blue">**NTP reads the demo:** object accuracy falls to 48% with the wrong demo. CVC keeps 65–69%, so a large share
  of its object choice comes from memory instead.</span>
- **The history and past-state slots carry that shortcut:** removing either costs 11–19 points. The delta tokens
  barely matter for the object (≤ 2 points).
- <span style="color:blue">**CVC needs memory for the program choice; NTP doesn't.** CVC's program accuracy drops to 77–78% without memory,
  while NTP gets 100% from state and demo alone.</span> The memory replaced inputs it did not need to replace.
- **Scope does not depend on memory.** It is identical in every memory ablation and drops to 32% only with the wrong demo.

## Stacking

| Variant | CVC r1 prog / obj | CVC r2 prog / obj | NTP prog / obj |
|---|---|---|---|
| `full` | 100.0 / 99.9 | 100.0 / 99.9 | 99.9 / 100.0 |
| `no_memory` | 70.0 / 83.4 | 79.7 / 65.1 | — |
| `no_history` | 99.8 / 96.5 | 99.8 / 80.8 | — |
| `no_deltas` | 94.6 / 99.9 | 95.6 / 100.0 | — |
| `no_states` | 93.7 / 92.5 | 96.2 / 86.9 | — |
| `memory_from_other_ep` | 72.8 / 82.1 | 73.1 / 64.4 | — |
| `spec_from_other_ep` | 99.9 / 58.5 | 99.8 / 71.7 | 97.5 / 65.3 |

- Teacher-forced, CVC stacking is as good as NTP (training curves are clean too: val object 99.9%, scope 97–98%).
- It shows the same memory dependence as sorting: program accuracy is 70–80% with the memory blanked or swapped.
- <span style="color:blue">The 64% / 80% closed-loop result therefore comes from rollouts, not training.</span> The likely mechanism is that
  closed-loop memory drifts away from the expert-built memory seen in training, and the model trusts it over state
  and demo. This is **not yet confirmed**: it needs closed-loop runs with per-step traces, and the DINOv3 + DeltaTok
  encoders are not available on this machine.
- r1 vs r2 disagree on 18 of 50 episodes, so seed variance is also large.

## Pepper r1

| Epoch | Val program accuracy | Val program loss |
|---|---|---|
| 94–98 | 96–97% | 0.15 |
| **99 (saved)** | **85%** | **2.56** |

- Train loss is 0.000 throughout, so this is a single destabilising update in the last epoch. <span style="color:blue">Training saves the
  final epoch with no model selection, so the spike shipped.</span> r2 had no spike.
- The closed-loop failure reproduces teacher-forced. <span style="color:blue">At the first step inside `pick`, r1 predicts `pick` instead of
  `move_to` on all 10 validation episodes</span>, which recurses `pick` → `pick` → … until "max depth 8 exceeded" with
  0 API calls (its eval record shows exactly this). r2 and NTP predict `move_to` on all 10.
- r1 also depends entirely on the state slots: program accuracy is 11% with `no_states`, the same as `no_memory`
  (r2: 61%).

| Pepper variant | CVC r1 prog | CVC r2 prog | NTP prog |
|---|---|---|---|
| `full` | 85.0 | 97.2 | 96.1 |
| `no_memory` | 11.1 | 57.8 | — |
| `no_states` | 11.1 | 61.1 | — |
| `spec_from_other_ep` | 84.4 | 96.7 | 95.6 |

## Smaller findings

- **Bowl lag.** The probe in `docs/training_and_eval.md` chose lag 15 for bowl, but the `CSC2626/cvc` model README
  and the wave-1 results table say 25 for all counting tasks. The lag is not stored in the checkpoint
  (`extra` has `spec_stride`, `merge_moves`, `pair`, `seed`, `history`) and not in the eval summary. Nothing
  verifies that training and eval used the same value.
- **Delta tokens are not normalised.** `SlotProjection.set_normalization` is only called with states, so
  `delta_mean` = 0 and `delta_std` = 1. This is harmless here: tokens have per-dimension std ≈ 0.44 and norm ≈ 40.
- **Sorting test set is not exactly 1:1.** In the CVC `sort_test.h5`, episodes `ep_00096`–`ep_00098`
  (`sort_097`–`sort_099`) have different seeds and demos from the NTP file (e.g. seed 191 vs 192).
  The other 97 sorting episodes and all of stacking and cleanup match.
- **Ruled out:** the training vs eval memory input mismatch for absent objects (both zero them), and the
  memory-driving order (the executor and `_replay_memory` agree).

## Suggestions for CVC

These are listed for Marc; none were tried here.

1. <span style="color:blue">**Stop the shortcut.** Randomly drop the whole memory (or the history and state slots) during training,
   or apply dropout on the context.</span> The target is a model that collapses like NTP under `spec_from_other_ep`
   and keeps program accuracy near 100% under `no_memory`.
2. <span style="color:blue">**Keep the best-validation checkpoint** instead of the final epoch (pepper r1).</span> Gradient clipping or
   learning-rate decay would also make late spikes less likely.
3. **Store `lag` (and `memory`) in the checkpoint `extra`** and have `ntp.rollout` read them, so evals can't mismatch.
4. **Confirm the stacking mechanism closed-loop.** Log the memory at each decision in a few failing rollouts,
   and compare it with the expert memory at the same call index.
