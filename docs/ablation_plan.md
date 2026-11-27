# Ablation plan — what affects CVC performance

Motivation: `docs/cvc_checkpoint_diagnosis.md` found that wave-1 CVC checkpoints use the memory as a
shortcut (program/object decisions read from memory instead of state + demo), and the recipe-v2
training round changed several parameters at once. `results/latest_results.md` shows the corrected
scale-up outcome: CVC wins decisively on ID counting (button n=3: 30/30 vs NTP 0/30) but loses on
OOD counts, pepper, and the long-horizon sorting task. The ablations below isolate which parameter
or mechanism is responsible. The colleague's `tools/diagnose_cvc.py` supplies the teacher-forced
measurement (7 input ablations, `--positions`, `--first-step`); training ablations use
`tools/run_pipeline.py`.

## Questions

1. **Does context/history dropout help or hurt?** Every scale-up CVC model used 0.15/0.15; there
   is no no-dropout control on the 200-episode data. The shortcut fix was designed for sorting/stacking,
   where memory should *not* replace the demo — for counting the memory *should* drive the count.
2. **Does best-checkpoint selection matter?** `.best` vs final epoch (bowl r2 final spiked).
3. **Is the shortcut gone?** Under `spec_from_other_ep`, a healthy model should collapse like NTP;
   under `no_memory`, program accuracy should stay near 100% on NTP-kind tasks.
4. **Which memory components carry the count signal?** `no_deltas` / `no_history` / `no_states`
   on the new counting models, with per-`n` closed-loop rollout as the behavioural readout.
5. **Does data scale substitute for memory?** 50-ep (wave 1) vs 200-ep (scale-up) NTP at n=3:
   wave-1 NTP was 0/30; with 4× data NTP is still 0/30 on button but improves on pepper (r2 17/20).
6. **Lag, pairing, disturbance**: secondary axes (lag 15/25/30, `pair=self`/`pair=task`, adversarial
   eval-time forces) — requires new token caches / spec-demo wiring; schedule after E1–E4.

## Experiments (in priority order)

| ID | Manipulation | Models / runs | Readouts | Cost |
|---|---|---|---|---|
| **E1** Dropout control | retrain CVC → `--context-dropout 0 --history-dropout 0` on the *same* 200-ep `cvc_v3` data; seeds 0/1, tasks button/bowl/pepper/sort/stack | 10 trainings × ~2 min | `diagnose_cvc.py` full + `spec_from_other_ep` + `no_memory`; closed-loop val50 + OOD (`.best` checkpoints) | ~1 h incl. evals |
| **E2** Checkpoint selection | evaluate both `{ck}.pt` (final) and `{ck}.pt.best` for all 12 scale-up checkpoints | 24 evals (reuse existing `.best` evals3) | success by n, count error; count how many final epochs spiked | ~30 min |
| **E3** Shortcut test on new models | `diagnose_cvc.py --ckpt checkpoints_v3/{task}_cvc_r{1,2}.pt.best --data cvc_v3/{task}_val50.h5 --lag 25 --ntp checkpoints_v3/{task}_ntp_r1.pt.best --positions --first-step` | 3 tasks × 2 seeds | the 7 ablation metrics; wrong-object classification; first-step program choice | ~20 min (GPU, offline HF env) |
| **E4** Component ↔ counting | cross E3's `no_deltas`/`no_history`/`no_states` teacher-forced results against per-`n` rollout failures (n=1 vs n=3 on ID; n=2/4/5 on OOD) | analysis only | which component predicts count failures; does history saturation explain n=4/5 | ~15 min |
| **E5** Lag grid (secondary) | train CVC at lags 15/30 on the 200-ep data (token caches must be generated at those lags) | 6 trainings + 12 evals | success by n vs lag; confirms the fixed-lag policy | few hours |
| **E6** Pairing + adversarial (secondary) | `pair=task` evals with spec demos (no new collection for NTP-kind; counting pairs from train files); eval-time disturbance hook (paper §VII-A) | 12 + 12 evals | spec-layout generalization; recovery under perturbation | ~2 h + code |

## Protocol

- Each training configuration: **≥ 2 seeds** (seed variance is large: wave-1 stacking 20%↔66%).
- Always train and evaluate on the **same file format** (`cvc_v3`), with the checkpoint's stored
  lag/memory read from `extra` (`ntp.rollout` does this automatically). Always use `.best`.
- Report: teacher-forced `acc/prog`, `acc/arg_obj`, `acc/scope`, `acc/eop`; closed-loop success
  overall and by `n`; mean count error; aborted/budget breakdown.
- Acceptance checks for a recipe change: (a) `spec_from_other_ep` collapses object accuracy on
  sorting (demo-dependence recovered), (b) `no_memory` keeps program accuracy ≈ 100% on NTP-kind
  tasks, (c) ID counting n=3 ≥ 25/30 with count error ≈ 0.
- Publish each accepted configuration's checkpoints and eval JSONs to HF; log raw results under
  `results/cvc/latest/` (superseded generations move to `results/cvc/history/<commit>/`).

## Immediate next step

E1 is the decisive missing control: it is a pure A/B on the same 200-episode data, cheap to train,
and answers whether the shortcut fix helped (sorting/stacking) at the cost of counting. E2–E4 can
run on existing artifacts in parallel with E1's training. E5/E6 wait for E1's verdict.
