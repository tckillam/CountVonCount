# Ablation study — what affects CVC performance

Motivation: the wave-1 checkpoint diagnosis (`tools/diagnose_cvc.py`) found that CVC models use the
memory as a shortcut (program/object decisions read from memory instead of state + demo), and the recipe-v2
training round changed several parameters at once. `results/latest_results.md` shows the corrected
scale-up outcome: CVC wins decisively on ID counting (button n=3: 30/30 vs NTP 0/30) but loses on
OOD counts, pepper, and the long-horizon sorting task. The elected ablations isolate which parameter
or mechanism is responsible. Teacher-forced measurement comes from `tools/diagnose_cvc.py`;
trainings and closed-loop evals from `tools/run_ablations.py`; the component cross-analysis from
`tools/ablation_e4.py`.

## Scope

Five experiments were elected and are the only ones in this round: **E1, E3, E7, E4, E6**. The
best-vs-final checkpoint comparison and the lag grid were not elected and are dropped from the
plan; fixed lags (counting 25, stacking/sorting 15) are kept with no re-probing.

| ID | Status | Question |
|---|---|---|
| **E1** | complete — 14 trainings + 22 closed-loop evals (incl. cleanup recipe-v2) | Does context/history dropout (0.15/0.15 vs 0/0) help or hurt, and on which tasks? |
| **E3** | complete — 5/5 teacher-forced diagnosis files | Is the memory shortcut gone, and does the shortcut measure track the dropout arms? |
| **E7** | complete — 5/5 teacher-forced component files | Which memory component carries the signal: rolling lag deltas, program history, or per-API-call album deltas? |
| **E4** | complete — `e4_analysis.md` regenerated after all evals landed | Which memory component carries the count signal (component ablation × per-`n` rollout failures)? |
| **E6** | complete — 12 `pair=task` + 12 adversarial evals | Does `pair=task` generalise, and how do NTP and CVC recover under eval-time adversarial forces? |

## Experiments

### E1 — dropout A/B (training control)

CVC retrained at `--context-dropout/--history-dropout` 0.15/0.15 (`drop`) and 0/0 (`nodrop`), two
seeds per arm, `--clip-grad 1.0`, best-validation checkpoints (`.best`), `pair=self`:

- counting (button/bowl/pepper): image-free `cvc_v3`, 200 train / 50 ID-val / 10 OOD episodes,
  100 epochs, lag 25 — 6 trainings (the `drop` arm is the published `checkpoints_v3` models).
- stacking/sorting: `cvc_v2` (1000/500 train episodes), 50 epochs, lag 15 — 8 trainings, both arms
  fresh so the A/B is unconfounded by the wave-1 recipe.

Closed-loop readouts: success overall and by `n`, mean count error, aborted/budget breakdown.
Stacking/sorting use the first 50 test episodes for every arm (sort_test has 100).

### E3 — teacher-forced shortcut test

`tools/diagnose_cvc.py --positions --first-step --json-out` on 5 models per counting task (2 `drop`
CVC, 2 `nodrop` CVC, 1 scale-up NTP) and 7 per NTP-kind task (4 fresh CVC, 2 wave-1 CVC, 1
baseline NTP). Seven input variants: `full`, `no_memory`, `no_history`, `no_deltas`, `no_states`,
`memory_from_other_ep`, `spec_from_other_ep`. Readouts: `acc/prog`, `acc/arg_obj`, `acc/scope`,
`acc/eop`; wrong-object classification; first-step program choice. The NTP reference is scored on
`full` + `spec_from_other_ep` only (it has no memory).

### E7 — memory-component ablation (Tier A, teacher-forced)

`tools/diagnose_cvc.py` gained two variants that split the previously combined `no_deltas`:
`no_anchor_deltas` (rolling lag pairs `D(t−L,t)`, `D(t−2L,t−L)`, `D(t−3L,t−2L)`) and
`no_album_deltas` (one album pair `D(k−L,k)` per primitive call end). Alongside `no_history`
(16-entry program history) and the `no_memory` floor, these isolate the three components on the
5 existing task sets using the existing checkpoints and cached validation samples — no training,
no new data, no rollouts. `tools/run_e7.py` is a resumable state machine writing `e7_{task}.json`;
it uses `--variants` to run only the 5 needed measurements. Inference-only: ~5 s per counting
task, ~1–3 min for stacking/sorting.

### E4 — component ↔ counting

`tools/ablation_e4.py` crosses `no_deltas` / `no_history` / `no_states` teacher-forced accuracies
against per-`n` closed-loop failures (ID n=1 vs n=3; OOD n=2/4/5), and assembles the E1/E3/E6
tables into `e4_analysis.md` / `e4_analysis.json`. Runs last, after all eval artifacts exist.

### E6 — pairing + adversarial

- 12 `pair=task` evals: the 12 scale-up `.best` models on ID val50, spec demos drawn from the
  matching `train200` file (0 self-fallbacks).
- 12 adversarial evals: stacking/sorting, wave-1 CVC r1/r2 and baseline NTP, `p=0` control vs
  `p=0.25` random force after each `release()` (paper §VII-A), 50 episodes each, seed 0.

## Protocol

- ≥ 2 seeds per configuration (seed variance is large: wave-1 stacking 20%↔66%).
- Same file format for both arms, explicit `--memory/--lag/--pair`, `.best` checkpoints, fixed lags.
- Every subprocess runs offline (`HF_TOKEN` unset, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`,
  `HF_HOME=$PWD/hf_cache`); outputs are validated then published atomically, so a restarted run
  resumes without half-written artifacts.
- Report: teacher-forced heads, closed-loop success overall and by `n`, mean count error, aborted
  breakdown.
- Results table: `results/latest_results.md` ("Ablation study"). Raw artifacts:
  `/mnt/data/ramy/cvc/ablations/` on RS1; accepted generations move to `results/cvc/latest/` and
  superseded ones to `results/cvc/history/<commit>/`.

## Notes on the run

- Two transient failures were fixed and re-run: an early stage validator rejected the 5 E3 diagnosis
  files (it demanded all 7 variants for the NTP reference), and the adversarial hook crashed on
  sorting because `env.set_task()` rebuilds the model with a shorter `nv` while joint addresses were
  cached from the first scene. Sorting `p=0.25` evals were retried by `tools/retry_adv_sort.py`; one
  attempt was OOM-killed and relaunched once memory freed. All 64 ablation stages and both retry
  stages are now `ok`.
- E1's sorting `nodrop` rollouts are slow because those models frequently hit the API-call budget.
- All artifacts are staged in `results/cvc/latest/` locally; HF uploads and the GitHub commit/push
  are pending the user's approval.
