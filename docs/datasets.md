# Datasets: formats, generation and verification

NTP and CVC train and evaluate on the same episode sets, so every comparison is 1:1.
The single source of truth is the raw trace, namely one HDF5 group per episode with one row per recorded timestep and the full program call tree under `events/`.
Training samples reference those traces and store no feature vectors.
This document describes the formats, how the CVC variants are derived from the published baseline traces and what is published on [Hugging Face](https://huggingface.co/datasets/CSC2626/cvc).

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

## Load-time preprocessing

The `.h5` files are never modified, and two transforms run in `ntp/data.py` when a file is loaded.

| Step | Tasks | What | Why |
|---|---|---|---|
| Drop zero-step calls | all | Remove primitive calls that took 0 sim steps and re-index their parents | Two identical states would otherwise demand different targets |
| Merge moves | stacking, sorting, cleanup | Fold consecutive same-object `move_to` calls into one call with the last mode | Matches the paper's API granularity and removes near-duplicate states |

Counting tasks are never merged because their repeated presses are the state-preserving ambiguity the memory must resolve.
After both transforms the reactive-ambiguity scan reports 0 on the NTP task kinds.
Absent and padded slots sit at the end effector in the core frames and are zeroed in the memory states.

## `cvc_v1` — delta tokens embedded

A `cvc_v1` file is the raw trace plus the delta tokens the memory will query.

```text
ep_XXXXX/
  attrs:  format="cvc_v1", delta_lag=L, dino_revision, deltatok_revision, token_created
  delta_pairs   (P, 2)  int32    # raw-timeline indices (u, v), u <= v; u clamped to >= 0
  delta_tokens  (P, 768) float32 # DeltaTok gDelta token for the frame pair at steps (u, v)
```

Each pair is `D(t-L,t)`, `D(t-2L,t-L)` or `D(t-3L,t-2L)` at every decision point, plus one album pair `D(k-L,k)` per primitive call end.
The lag L is fixed per file, namely 25 for the counting tasks and 15 for the others, and encoder provenance is stored in the attributes.
Tokens attach to the stored timeline, and frames can be regenerated from `(seed, task_id)` if another lag is wanted.
The file is its own token source, so `--delta-cache file.h5` trains CVC directly from it.

## Generation — deterministic from seeds

The same task with the same seed always produces the same episode, and every episode records its `seed` and `task_id`.
A run starts at `--seed0` and advances one seed per attempt, so failed expert attempts are discarded without disturbing the sequence.
Counting tasks draw their task list from a generator seeded with `--seed0` and run one attempt per seed.
The counting scale-up sets are fresh collections of 200 training, 50 ID-validation and 10 OOD episodes per task, all tokenized at the fixed lag 25.

## CVC dataset variants — derived from the published traces

Several CVC datasets are built from the published NTP baseline traces rather than collected again, so both models see the same episodes.
The published traces are state-only, so the CVC pipeline adds the frames the memory needs and encodes them as delta tokens.
For counting tasks the frames are re-created by replaying the logged actions through the collector env, while for stacking, sorting and cleanup open-loop replay drifts through contacts, so frames come from seed regeneration with the published recipes instead.
Every candidate lag is tokenized in the same pass, and the lag is then probed for the counting tasks.
`tools/make_cvc_dataset.py` writes `cvc_v1` files whose states and events are byte-identical to the baseline, with the chosen lag's tokens attached.
The NTP-kind files also embed merged call trees.
The per-lag caches are kept locally and are not published.

## Verification

Running a generation command twice produces byte-identical arrays.
Rebuilding a stored episode from its task and seed reproduces the published copy.
The regenerated CVC datasets match the published baseline traces structurally, episode for episode, with object positions equal to machine float noise.
Small float differences can grow over long contact-rich episodes, so distribution equality is the goal rather than cross-machine bit-identity.

## Published files

| Repo | Files |
|---|---|
| HF `CSC2626/ntp` (dataset) | `stack/sort/cleanup_{train,test}.h5` (6 files); counting sets and `*_spec.h5` pair=task demos archived under `history/907bc86/` |
| HF `CSC2626/cvc` (dataset) | `stack/sort/cleanup_{train,test}.h5` (lag 15, merged), `button/bowl/pepper_{train,val,ood}.h5` (lag 25, 200/50/10 episodes), `history/401c484/` (archived 50-episode counting sets), `results/latest/` (evaluation outputs) and `results/latest/memory_component_ablation/` (single-component study) |
| HF `CSC2626/cvc` (model) | 12 recipe-v2 checkpoints, 12 single-component ablation checkpoints under `latest/memory_component_ablation/`, with wave-1 checkpoints archived under `checkpoints/history/401c484/` |

Counting datasets are built from the published traces with frames replayed from logged actions, while cleanup, stacking and sorting use regenerated frames.
The counting scale-up sets are fresh collections, and the fixed-lag policy applies to all new data without re-probing.
See the [main README](../README.md) for download commands and the model repos.
