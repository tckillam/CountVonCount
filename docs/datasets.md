# Dataset formats (adopted)

Two dataset formats are in use. Both are *raw traces*: one HDF5 group per episode, one row per
recorded timestep (`T+1` rows; the collector appends a terminal observation with a zero action),
with the full program call tree under `events/`. Raw traces are the single source of truth —
training views (index cards / samples) point back into them and never bake feature vectors.

This file supersedes `DatasetFormatSuggestion.md` (deleted; its Option 2 — regenerate frames from
seed instead of storing them — is what both formats now do).

## A. Adopted NTP training format — `raw_trace_v1` (state-only)

This is what Theo published to `https://huggingface.co/datasets/CSC2626/ntp`
(`stack/sort/cleanup` train+test, `button/bowl/pepper` train+val; ~259 MB total).

```text
ep_XXXXX/                              # one group per episode
  attrs:  format="raw_trace_v1", task_id, split, success, n_steps, seed, task_kind,
          obj_keys (comma-separated), obj/constraints..., spec (goals json)
  obj_pos    (T+1, N, 3)  float32  # world frame; N padded across the task (stacking: 16 = 8 cubes + 8 pads)
  obj_valid  (T+1, N)     bool/int # 0 for absent / padded slots
  eef_pos    (T+1, 3)     float32
  grip       (T+1,)       float32  # gripper command in effect BEFORE this step's action (-1 open at reset)
  action     (T+1, 7)     float32  # the logged OSC command (last row: zero-action terminal marker, never applied)
  prog_id    (T+1,)                # per-step program-vocabulary id
  events/name,args(json),parent,depth,start,end,ok,prog_id   # full program call tree, ok = per-call success
# no `image` dataset: frames are regenerable from (seed, task_id) — docs/dataset_generation.md
```

Load semantics (`ntp/data.py:load_h5_episodes`):
- `drop_noops=True` (default): zero-step primitive calls (`start == end`) are removed and parents
  re-indexed. They give a reactive policy two targets for one input (the no-op, then the next
  call, from the same state) and cost 80 points of closed-loop success on stacking
  (docs/training_and_eval.md). The raw file keeps them for provenance.
- absent/padded slots are placed at the eef for the core frames (relative offset 0) and zeroed in
  the memory states.
- a directory or glob path loads files in sorted order (canonical episode order).

## B. Adopted CVC training format — `cvc_v1`

Same episode schema as the NTP format, **minus the `image` dataset**, plus the DeltaTok tokens
the memory consumes, stored at the timesteps where they are relevant. This makes a CVC dataset
self-contained (no separate token cache, no images to store), space-efficient (~0.3 MB of tokens
per episode), and pushable to Hugging Face for exact reproduction of CVC training runs.

Per-episode additions:

```text
ep_XXXXX/
  attrs:  format="cvc_v1", delta_lag=L, dino_revision, deltatok_revision, token_created, ...
  delta_pairs   (P, 2)  int32    # raw-timeline indices (u, v), u <= v; u clamped to >= 0
  delta_tokens  (P, 768) float32 # DeltaTok gDelta token for the frame pair at steps (u, v)
```

Semantics:

- **`delta_lag` L** — the number of control steps between the two frames of every delta pair
  (one lag per file; the memory is trained and rolled out at this lag).
- **Pair set** — exactly the pairs `StateEvolutionMemory` queries when the episode is replayed at
  lag `L` through `ntp.data._replay_memory`:
  for every decision point `t` (a sample's `state_t`): `(t-L, t)`, `(t-2L, t-L)`, `(t-3L, t-2L)`;
  for every primitive call end `k`: `(k-L, k)`; every `u` clamped to `>= 0` (the memory clamps to
  the episode start). Operationally: drive the memory with a recording `token_fn` — that set is
  normative. **Supersets are legal** (loaders ignore extra pairs; extra coverage also survives the
  load-time noop drop, which removes queries but never adds them). Missing pairs simply leave
  those delta rows invalid.
- **Tokens are content, not features of a stored frame** — the `(u, v)` indices refer to the state
  timeline (which the file still stores); the frames themselves are regenerable from
  `(seed, task_id)` if a different lag is ever wanted (re-collection + re-tokenization).
- **Encoder provenance is mandatory**: `dino_revision` (facebook/dinov3-vitb16-pretrain-lvd1689m),
  `deltatok_revision` (Amazon-FAR/deltatok-kinetics checkpoint hash), and the creation date.
  Tokens from different encoder revisions must not be mixed within a training run.
- Everything else (state arrays, `events/` with `ok`, `drop_noops` at load, file naming
  `{task}_{split}.h5`) is identical to the NTP format, so both loaders share one code path
  (`load_h5_episodes` skips/accepts by the `format` attr).

## Distribution

- NTP datasets: HF repo `CSC2626/ntp` (published; see `docs/training_and_eval.md` for the
  training configs and rollout results these support).
- CVC datasets: HF repo `CSC2626/cvc` (planned), same file naming, `format="cvc_v1"`.
  Expected size for stacking (1000 episodes): ~200 MB of state arrays + ~280 MB of tokens.

## Conversion

`tools/make_cvc_dataset.py` (to be written): raw traces + the `delta_tokens_v1` cache
(`tools/compute_delta_tokens.py`) -> `cvc_v1` files, copying each episode's pairs/tokens by
`(task_id, seed)` and stamping the encoder revisions and lag. Regeneration of any underlying
artifact is deterministic from seeds (docs/dataset_generation.md), so a lost cache or a new lag
costs GPU time, not data.
