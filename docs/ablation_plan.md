# Ablation study — what affects CVC performance

CVC adds a memory to NTP so a policy can handle tasks whose next action depends on earlier steps — for example pressing a button exactly *n* times, where the count is never an observation. Two questions drove this round: does the recipe-v2 training change (dropout + best-checkpoint selection) actually help, and which part of the memory does the model use? Six studies were run; all are complete. Numbers are in `results/latest_results.md`.

All studies reuse existing checkpoints and datasets, two seeds per configuration, `.best` checkpoints and fixed lags (counting 25, stacking/sorting 15). Runs are offline and resumable (`tools/run_ablations.py`, `run_cleanup_v2.py`, `run_e7.py`, `retry_adv_sort.py`, `ablation_e4.py`, `run_memory_components.py`).

## Studies

### Dropout A/B

**What it does** — train the same CVC model twice on the same data, once with context/history dropout 0.15 (`drop`) and once without it (`nodrop`), then compare closed-loop task success on all six tasks. **Why** — recipe-v2 added dropout to stop the model reading its next action out of the memory instead of the scene; this isolates that one change.

**Conclusion**: dropout is the main win — decisive on sorting, pepper and button r1; only bowl r1 regresses, and seed variance is large.

### Teacher-forced shortcut test

**What it does** — feed a trained model the correct answer at every step, then zero or swap parts of its input (all memory, program history, delta tokens, states, another episode's memory or demo) and measure prediction accuracy. **Why** — shows whether the model uses the scene and demo, or has learned to cheat by reading the answer from its memory.

**Conclusion**: without dropout the model depends on memory (54–79% vs 94–100% program accuracy when memory is removed); dropout breaks that shortcut.

### Memory-component test

**What it does** — same teacher-forced setup, but zero one memory component at a time: rolling lag delta pairs, the 16-entry program history, or the per-API-call "album" delta pairs. Inference only: no training, no new data, no rollouts. **Why** — identifies which of the three parts of the memory the model actually reads.

**Conclusion**: per-API-call album deltas are the most-used component on counting; lag deltas and history are nearly redundant. Teacher-forced only — this measures reliance, not what makes the policy succeed.

### Component ↔ counting

**What it does** — cross the teacher-forced component scores above with per-count closed-loop failures (ID n=1 vs n=3; OOD n=2/4/5) in one report (`e4_analysis.md`). **Why** — tests whether a weak memory component explains the failures on higher counts.

**Conclusion**: teacher-forced scores stay high while OOD n≥4 is 0% for every arm — the unseen-count ceiling is an execution/generalization limit, not a missing memory representation.

### Pairing + adversarial

**What it does** — two eval-time stress tests. *Pairing* shows the model a demonstration from a different episode of the same task instead of its own. *Adversarial* applies a small random force to objects after each placement (`p=0` control vs `p=0.25`, paper §VII-A). **Why** — checks whether CVC generalises beyond the exact demo layout and whether its memory helps it recover from perturbations.

**Conclusion**: button is invariant to the demo, but bowl/pepper collapse under a swapped demo; random forces roughly halve success for both architectures, with no advantage from memory. The NTP core policy is not capable to generalize well enough to these conditions and the added memory doesn't help in that regard.

### Trained single-component memory

**What it does** — train button and bowl models with one active memory component (`states`, `deltas` or `history`), two seeds each, then evaluate them on the same ID `val50` and OOD sets as the published full-memory models. Inactive slots are zeroed at training and eval, keeping the 1,089-value context and the parameter count fixed. **Why** — the inference-only component test measures reliance, not sufficiency; full-memory CVC and memory-less NTP results already exist as controls.

**Runs**: 12 trainings and 24 closed-loop evals, recipe-v2 dropout 0.15/0.15, lag 25, no new data (`tools/run_memory_components.py`). Primary metric is ID `val50` success split by count (n=1 vs n=3); teacher-forced accuracy does not discriminate. Report: `results/cvc/latest/memory_component_ablation/e_memory_components.md`.

**Conclusion**: program history alone is sufficient and matches full memory (100% ID val50 on both tasks); deltas alone are noisy, states alone fail. Numbers in `results/latest_results.md`.

## Run notes

- Two transient failures were fixed and re-run: a stale stage validator rejected the shortcut-test files, and the adversarial hook crashed on sorting because `env.set_task()` rebuilds the model with a shorter `nv` while joint addresses were cached. One retry was OOM-killed and relaunched once memory freed. All 64 ablation stages, both retry stages and the 37 single-component stages finished cleanly.
- Raw artifacts: `/mnt/data/ramy/cvc/ablations/` and `/mnt/data/ramy/cvc/memory_components/` on RS1, mirrored into `results/cvc/latest/` and `results/cvc/latest/memory_component_ablation/`.
