# Plan: counting-task dataset for the VLA / memory model

**Status (2026-11-23): superseded by adoption.** The counting tasks now use the adopted
**raw-trace format** (`docs/datasets.md`): recollected with 512² frames, `obj_valid`,
`events/ok`, vocabulary attributes, and per-episode `count` — see
`docs/counting_milestone.md` for the resulting NTP-vs-CVC comparison. The tables below are kept
as the record of the format decisions that were made.

---

**Goal:** `collect_memory.py` (press button / lift bowl / pour pepper) writes the same **raw-trace format** as
`collect_ntp.py`, with the extra fields a VLA with memory needs. Afterwards one loader (`ntp_samples.py`) reads all
6 tasks, and NTP, CountVonCount and the VLA all train from the same files.

**Why:** the counting tasks still use the old format. They have no `obj_valid`, no `events/ok`, `prog_id` is an
event index, there are no vocabulary attributes, images are only 128 px and off by default, and the language
instruction is only an episode attribute. These are the memory tasks, so they are the ones the VLA needs most.

Background: `docs/datasets.md` (the adopted raw-trace formats), README section "Raw-trace format".
