# Datasets: formats, generation and verification

All models (NTP baseline and CVC) train and evaluate on the same raw-trace datasets. Raw traces
are the single source of truth: one HDF5 group per episode, one row per recorded timestep (`T+1`
rows; the collector appends a terminal observation with a zero action), with the full program call
tree under `events/`. Training views (index cards / samples) point back into them and never bake
feature vectors.

## Episode schema

```text
ep_XXXXX/                              # one group per episode
  attrs:  format, task_id, split, success, n_steps, seed, task_kind,
          obj_keys (comma-separated), spec (goals json)
  obj_pos    (T+1, N, 3)  float32  # world frame; N padded across the task (stacking: 16 = 8 cubes + 8 pads)
  obj_valid  (T+1, N)     bool/int # 0 for absent / padded slots
  eef_pos    (T+1, 3)     float32
  grip       (T+1,)       float32  # gripper command in effect BEFORE this step's action (-1 open at reset)
  action     (T+1, 7)     float32  # the logged OSC command (last row: zero-action terminal marker, never applied)
  prog_id    (T+1,)                # per-step program-vocabulary id
  events/name,args(json),parent,depth,start,end,ok,prog_id   # full program call tree, ok = per-call success
# no `image` dataset: frames are regenerable from (seed, task_id)
```

## Load-time preprocessing (in `ntp/data.py`; the `.h5` files are unchanged)

| Step | Tasks | What | Why |
|---|---|---|---|
| Drop zero-step calls (`drop_noop_calls`) | all | Primitive calls that took 0 sim steps are removed, parents re-indexed | Same input, two targets (`docs/ntp_and_cvc_architecture.md` §9). Cost 80 points of closed-loop stacking success before the fix. Raw files keep them for provenance |
| Merge moves (`merge_moves`, default on for the NTP task kinds — **never counting**) | stacking, sorting, cleanup | Consecutive same-object `move_to` calls fold into one call with the last mode: pick = `move_to(obj, at)`, grip, `move_to(obj, safe)` | The paper's API granularity. Removes near-duplicate states that made the reactive core loop; the rollout expands merged calls back into the expert's phases. Counting keeps its repetition ambiguity — that is what memory is for |

After both steps the reactive-ambiguity scan reports 0 ambiguous steps on stacking, sorting and
cleanup. Absent/padded slots sit at the eef in the core frames (relative offset 0) and are zeroed
in the memory states. A directory or glob path loads files in sorted order (canonical episode
order).

## `cvc_v1` — delta tokens embedded (CVC only)

```text
ep_XXXXX/
  attrs:  format="cvc_v1", delta_lag=L, dino_revision, deltatok_revision, token_created
  delta_pairs   (P, 2)  int32    # raw-timeline indices (u, v), u <= v; u clamped to >= 0
  delta_tokens  (P, 768) float32 # DeltaTok gDelta token for the frame pair at steps (u, v)
```

- **`delta_lag` L** — control steps between the two frames of every delta pair (one lag per file).
- **Pair set** — exactly the pairs `StateEvolutionMemory` queries when the episode is replayed at
  lag `L`: for every decision point `t`: `(t-L, t)`, `(t-2L, t-L)`, `(t-3L, t-2L)`; for every
  primitive call end `k`: `(k-L, k)`; `u` clamped to `>= 0`. Operationally: drive the memory with a
  recording `token_fn` — that set is normative. **Supersets are legal** (the set survives the
  load-time noop drop and move merging, which remove queries but never add them); missing pairs
  leave those delta rows invalid.
- Tokens attach to the stored timeline; frames are regenerable from `(seed, task_id)` if a
  different lag is wanted.
- **Encoder provenance is mandatory** (`dino_revision`, `deltatok_revision`, creation date).
- File naming `{task}_{split}.h5` is shared with the NTP format, so both loaders share one code
  path; `--delta-cache file.h5` trains CVC directly from the file (it is its own token source).

Conversion: `tools/make_cvc_dataset.py` (raw traces + a `delta_tokens_v1` cache from
`tools/compute_delta_tokens.py` -> `cvc_v1`; `--merge-moves` embeds a merged call tree with
per-step `prog_id` remapped). The lag is probed per task (`tools/count_probe.py`; see
`docs/training_and_eval.md`, "Delta-token lag choice").

## Generation — deterministic from seeds

The same task with the same seed always produces the same episode (verified: same command twice
gives byte-identical arrays; two stored episodes rebuilt from their stored task + seed matched the
published copies exactly). Every episode stores its `seed` and `task_id`.

**Seeds**: a run starts at `--seed0` and adds 1 per **attempt**, including failed ones (the expert
fails ~30% of stacking attempts; failed demos are discarded and the collector retries with the
next seed). Parallel pieces therefore use disjoint seed blocks: training piece `k` starts at
`k × 1,000,000`, so ranges never overlap.

**Test vs training sets**: test files were single runs from `--seed0 0` (reproduce with the README
commands). Training files were collected in parallel pieces — process `k` takes every `n`-th task
of the split file's `train` list (`train[k::n]`) with `--seed0 k×1,000,000`; the pieces were then
merged in order (`_0`, `_1`, …) with episodes renumbered. A different merge order gives the same
episodes in a different order. Per-episode wall time on one core: stacking ~6 s, sorting ~7 s,
cleanup ~3 s (≈ 3.5 h total for the three training sets).

**Spec demos for `pair=task`** (`datasets/collect_spec_demos.py`): one extra demo per successful
episode — same objects, goal order and constraints, new layout from a fresh seed (seed blocks
20,000,000 / 30,000,000 / 100,000,000 for stack-train / sort-train / test specs; per-episode
attempt counters, so a seed depends only on the episode). Source files are never modified; the
new demos go to separate `*_spec.h5` files.

**Counting tasks** (`collect_memory.py`): the task list (count `n`, colour) is drawn from a
generator seeded with `--seed0`, then episodes run with seeds `seed0, seed0+1, …`, one per attempt
(failed attempts retry the same task). Single-process runs (50 train episodes per task; small
enough to never need splitting). The published val files were collected with `--variants` (2 demos
per OOD variant, `--seed0 5000`); the CVC variants are derived from these published traces (see
"CVC dataset variants" below).

**New collections**: `--seed-scheme task_block` (`datasets/seeding.py`) gives each task a disjoint
block of 1000 seeds (`seed0 + task_index × 1000 + attempt`), making runs split-independent. The
default stays `counter` so every command above still reproduces the current files exactly
(`tests/test_seeding.py`); each file records its scheme in the `seed_scheme` attr.

## CVC dataset variants — derived from the published traces (1:1 with NTP)

CVC datasets are not collected independently: they are **built from the published NTP baseline
traces** (HF `CSC2626/ntp`), so both models train on the same episodes. The published traces are
state-only; the CVC pipeline adds the frames the memory needs and encodes them as delta tokens:

1. **Render frames per episode** (`tools/render_tokens.py`). Frames are re-created on the stored
   timeline — one episode's frames in RAM at a time, never a full image-bearing trace (an image
   trace decompresses to ~65 GB; peak usage here is ~250 MB):
   - **Counting tasks**: replay the episode's logged `action` rows through the collector env.
     Verified per task: frame 0 byte-exact, `obj_pos` within 0.03–3 mm over the episode.
   - **NTP task kinds** (stacking, sorting, cleanup): open-loop action replay drifts through
     contacts (up to 25–40 cm by episode end), so frames come from **seed regeneration** with the
     published recipes instead — the re-run expert corrects closed-loop and reproduces the stored
     states to machine float noise (stacking: worst 8 µm, `tools/compare_datasets.py`).
2. **Tokenize every candidate lag in the same pass.** The pair sets are exactly the memory's
   training-time queries (`record_pairs`, identical machinery to `tools/compute_delta_tokens.py`);
   a ring buffer per lag covers the rolling pairs, and the frames are discarded after the pass.
3. **Probe the lag** (`tools/count_probe.py`) on the traces + per-lag caches. Defined for the
   counting tasks only (hysteresis-counter ground truth); stacking/sorting/cleanup have no count
   signal and keep the default lag 15.
4. **Build** (`tools/make_cvc_dataset.py --traces <published files> --cache <per-lag cache>
   --lag <chosen>`): `cvc_v1` files with the baseline's states/events byte-identical plus the
   chosen lag's tokens. Stacking additionally embeds the merged call tree (`--merge-moves`).
5. **Verify, then publish** to HF `CSC2626/cvc`: pair-set identity against previously published
   caches, cache-miss-free training replay, frame-0 exactness, and the `--replay` adapter check.

The per-lag token caches (`render_tokens/{task}.h5`, `delta_tokens_v1` format, one file per task
covering all its splits) are **retained locally on RS1** (`/mnt/data/ramy/cvc/render_tokens/`) and
never discarded: the published dataset embeds only the chosen lag's tokens, but the caches hold
every candidate lag computed (counting: 15/20/25/30; NTP kinds: 15/25) and can serve future
experiments (alternate lags, new probes, offline analyses) without re-rendering. They are not
published (multi-GB growth per extra lag); regenerate on demand instead.

## Verification

- Same command run twice: byte-identical arrays (actions, positions, gripper, programs, `ok`).
- Two stored training episodes rebuilt from their stored task + seed: identical to the published
  copies.
- Regenerated datasets vs the published HF snapshot (`tools/compare_datasets.py`,
  `tools/compare_counting.py`): stacking — every episode matches on seed, task_id, n_steps and the
  full event tree; `obj_pos` within machine float noise (byte-exact 131/1000, worst 8 µm; test
  worst 0.8 mm — contact amplification). Counting — button train within 0.1 mm on all 50
  episodes; bowl/pepper contact-chaos divergence and different retry (burn) patterns; val sets
  share the variant mix but differ in episode order. Same task distribution throughout; tokens
  attach to the local timeline.
- Caveat: machine-level float differences can grow over long contact-rich episodes; cross-machine
  bit-identity is not a goal — distribution equality is.

## Published files

| repo | files |
|---|---|
| HF `CSC2626/ntp` (dataset) | `stack/sort/cleanup_{train,test}.h5`, `button/bowl/pepper_{train,val}.h5`, plus `*_spec.h5` pair=task demo files (~420 MB total) |
| HF `CSC2626/ntp` (model) | `checkpoints/*.pt` — the baseline's final checkpoints |
| HF `CSC2626/cvc` (dataset) | 12 files, two per task: `stack_{train,test}.h5` (lag 15, merged trees), `sort_{train,test}.h5` (lag 15, merged), `cleanup_{train,test}.h5` (lag 15, merged), `button/bowl/pepper_{train,val}.h5` (lag 25); plus `scaleup/{button,bowl,pepper}_{train200,val50,ood}.h5` (200-ep counting scale-up, lag 25) and `results/latest/evals3_*.json` |
| HF `CSC2626/cvc` (model) | `checkpoints/{task}_cvc_r{1,2}.pt` — 12 CVC checkpoints (two seeds per task); plus `checkpoints/scaleup/{task}_{cvc,ntp}_r{1,2}.pt` — the 12 best-validation scale-up checkpoints |

Provenance of the CVC datasets (1:1 with the baseline's episodes, see "CVC dataset variants"):
- **counting** — built from the published traces; frames re-rendered by replaying the logged
  actions (verified frame-0 exact, ≤3 mm); states byte-1:1 with the baseline. The scale-up sets
  (`scaleup/`) are fresh collections: 200 train episodes from the ID distribution, 50 ID-val
  episodes (the 5 ID variants × 10 demos), and 10 OOD episodes (the 5 OOD variants × 2 demos,
  counts n = 2/4/5 and untrained colours); all tokenized at the fixed lag 25.
- **cleanup** — built from the published traces; frames from seed regeneration; per-episode seeds
  matched the baseline exactly, states float-close (median 0.000 mm).
- **stacking, sorting** — built from our regenerated traces: the experts' failure-rate chaos shifts
  per-episode seed assignment on a minority of episodes, so per-episode 1:1 is impossible across
  machines (stacking piece 6 burn-shifted by one failure; sorting structural 47–123/125 with seeds
  matching where compared). Distribution-1:1 was validated structurally against the published
  files; the datasets are self-consistent with their tokens.
