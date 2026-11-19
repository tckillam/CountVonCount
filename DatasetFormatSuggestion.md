# Dataset Format Suggestion

## Unify the dataset / NTP sample format before training CountVonCount

**Issue:** The `datasets` and `ntp` branches define training data differently: `ntp_samples.py:69` bakes 3N+1 features (25 values for 8 cubes) into sample H5s, while `ntp/data.py:77-84` builds 3N+4 (28). Only stacking samples exist, so counting traces can't be loaded. The final architecture also needs per-slot valid bits and images, which neither format has. Thus, the format needs further coordination.

**Suggestion:** The dataset to be created is the raw trace dataset: one HDF5 group `ep_XXXXX` per episode, with an entry at every recorded timestep — `T+1` rows including the terminal observation — in the following format. Keep the existing keys; add the marked ones:

```text
# raw trace: ep_XXXXX — one row per timestep
obj_pos       (T+1, N, 3)  float32   # world frame; N padded across all tasks (e.g. 8)
obj_valid     (T+1, N)     bool      # NEW: 0 for absent distractor slots
eef_pos       (T+1, 3)     float32
grip          (T+1,)
image         (T+1, 512, 512, 3) uint8  # NEW: Needed for the CountVonCount memory DeltaTok tokenization
events/{name,args,parent,depth,start,end,ok}  # NEW: ok = per-call success flag
# note: store program names/IDs, not just prog_id (currently an event index)
```

`T` = `n_steps`; arrays are `T+1` because collectors append a terminal obs with a zero action (`datasets` README:66, `collect.py:89-92`).

`eef` = `End Effector`

This raw-trace dataset is the single source of truth. Both baseline NTP and CountVonCount derive their own training datasets from it: baseline NTP derives samples whose observation view is built as `[obj − eef, eef_xyz, grip]` (3N+4), with its own program/scope vocabulary and spec stride; CountVonCount derives samples whose observation view is object positions + valid bits for the per-object encoder, with Δ tokens and program history assembled on the fly into the 33-slot memory context. In both cases a derived sample is an index card pointing back into the raw trace, never a baked feature vector:

```text
sample_i = {
  ep_id, spec_start, spec_end, state_t,
  prog_in, prog_out,        # program IDs (not event indices)
  eop, scope_start, scope_end,
  args...,                  # obj/mode as IDs
  # memory context built on the fly from raw frames via a factory, not stored
}
```

#### A foot note for Theo (baseline NTP)

**Keep the NTP baseline free of memory design decisions.** **Issue:** The `ntp` branch has an optional `context` hook shaped for the old proposal's 17×769 visual-only memory (the updated one is now state based). It's inert by default (`context_encoder=None` → `ctx_dim=0`; `NullMemory` is a no-op), so the baseline is still faithful NTP. **Suggestion:** Drop or relabel the stale 17×769 / "nothing else needs to change" claims in `memory.py` and `docs/ntp.md:271-304`. CountVonCount branch will own the memory architecture and all NTP↔memory integration.
