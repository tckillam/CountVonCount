"""State-evolution memory for CountVonCount (state-based EvoMem-VLA variant).

Memory layout (proposal Fig. 2, updated state-based diagram): 33 slots, each projected to
32 values + 1 valid bit = 33, concatenated into a 1,089-value context for the core network's
first layer.

    slot  0        s(0)                              initial state ("cover")
    slots 1..6     d3, s(t-2L), d2, s(t-L), d1, s(t)  rolling window, newest last, L = lag
                  d1 = D(t-L -> t)  d2 = D(t-2L -> t-L)  d3 = D(t-3L -> t-2L)
    slots 7..16    dk1, sk1, ..., dk5, sk5           keyframe album: one pair per primitive
                                                  API call, oldest dropped when full
    slots 17..32   program history: 16 entries (prog, arg, ok), oldest first

`d` rows hold a 768-d DeltaTok token — the frozen gDelta encoder applied to the DINOv3
features of an ordered frame pair. `s` rows hold raw object positions (N, 3), world frame.
History rows hold (program id, argument id, ok flag).

The split is deliberate (see `ntp/memory.py`): the `Memory` is a *non-learned* buffer — the
frozen DINOv3 + DeltaTok encoders live behind its `delta_fn` — while `SlotProjection` is the
learned per-slot projection passed to `NTP` as its `context_encoder` (out_dim = 1,089).

Train/inference consistency: `ntp.data._replay_memory` and `ntp.executor.NTPExecutor` drive
the same protocol — one `step()` per control step, one `update_call()` per program call
(primitive *and* non-primitive) when it returns, `read()` at every decision point.
"""
from __future__ import annotations

from collections import deque
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .programs import ProgramSet

# ------------------------------------------------------------------------------------------------
# Layout constants
# ------------------------------------------------------------------------------------------------

LAG = 15                          # control steps between the frames of a delta pair
DELTA_DIM = 768                   # DeltaTok token width (DINOv3 ViT-B/16)
N_KEYFRAMES = 5                   # keyframe album capacity
N_HISTORY = 16                    # program history capacity
N_ANCHOR = 7                      # s(0) + 3 x (delta, state)
N_SLOTS = N_ANCHOR + 2 * N_KEYFRAMES + N_HISTORY      # 7 + 10 + 16 = 33
RAW_WIDTH = DELTA_DIM + 1         # room for one delta token + the valid bit
SLOT_VALUES = 33                  # 32 projected values + valid bit
CONTEXT_DIM = N_SLOTS * SLOT_VALUES                   # 33 * 33 = 1,089
VALID_COL = DELTA_DIM             # last column of every raw row

ANCHOR_STATE_SLOTS = (0, 2, 4, 6)
ANCHOR_DELTA_SLOTS = (1, 3, 5)
ALBUM_DELTA_SLOTS = tuple(N_ANCHOR + 2 * i for i in range(N_KEYFRAMES))
ALBUM_STATE_SLOTS = tuple(N_ANCHOR + 2 * i + 1 for i in range(N_KEYFRAMES))
HISTORY_SLOTS = tuple(range(N_ANCHOR + 2 * N_KEYFRAMES, N_SLOTS))

STATE_SLOTS = ANCHOR_STATE_SLOTS + ALBUM_STATE_SLOTS
DELTA_SLOTS = ANCHOR_DELTA_SLOTS + ALBUM_DELTA_SLOTS

# The three independently trainable memory components (single-component study).
COMPONENTS = ("states", "deltas", "history")
COMPONENT_SLOTS = {"states": STATE_SLOTS, "deltas": DELTA_SLOTS, "history": HISTORY_SLOTS}


# ------------------------------------------------------------------------------------------------
# History argument ids
# ------------------------------------------------------------------------------------------------

def history_arg_ids(programs: ProgramSet) -> tuple[Callable[[str, dict[str, Any]], int], int]:
    """Map a program call to one categorical "argument id" for the history slots.

    Mixed radix over the call's *categorical* arguments (e.g. move_to(obj, mode)); programs
    without categorical arguments (grip, release, non-primitives) map to 0 = "no argument".
    Returns (arg_fn, n_arg_ids) where n_arg_ids is the size of the id vocabulary.
    """
    vocab: list[tuple[int, ...] | None] = []
    n = 1
    for p in programs.programs:
        radices = tuple(len(a.choices) for a in p.args if a.kind == "cat")
        vocab.append(radices or None)
        if radices:
            n = max(n, 1 + int(np.prod(radices)))

    def arg_fn(name: str, args: dict[str, Any]) -> int:
        pid = programs.id(name)
        radices = vocab[pid]
        if not radices:
            return 0
        v = 0
        for a in programs[pid].args:
            if a.kind != "cat":
                continue
            val = args.get(a.name)
            v = v * len(a.choices) + (a.choices.index(val) if val in a.choices else 0)
        return v + 1                      # 0 is reserved for "no argument"

    return arg_fn, n


# ------------------------------------------------------------------------------------------------
# Memory (non-learned)
# ------------------------------------------------------------------------------------------------

class StateEvolutionMemory:
    """Non-learned 33-slot state-evolution buffer. See the module docstring for the layout.

    Args:
        n_objects:   tracked object slots; a state row is their (N, 3) positions.
        delta_fn:    frozen `(frame_u, frame_v) -> (768,)` encoder (DINOv3 + DeltaTok gDelta).
                     None (e.g. while delta tokens are not yet cached) leaves delta rows
                     invalid; state rows and program history work without it.
        program_ids: `name -> id` (dict or callable, e.g. `programs.id`); needed for the
                     program history. None logs every program as id 0.
        arg_fn:      `(name, args) -> id` from `history_arg_ids`. None logs arg 0.
        lag:          control steps between the frames of a delta pair.
        token_fn:    `(u, v) -> (768,) | None` by step indices — cached DeltaTok tokens (todo 5)
                     or a pair recorder; checked before `delta_fn`.

    Memory cost of replay snapshots: `read()` is (33, 769) float32 ~= 100 KB. One snapshot per
    *distinct* sample timestep is kept per episode (~5.7 GB for the full 1,000-episode stacking
    set); train at that scale only after todo item 5 (delta tokens cached to HDF5, snapshots
    rebuilt on the fly).
    """

    def __init__(self, n_objects: int, delta_fn: Callable | None = None,
                 program_ids: Any = None, arg_fn: Callable | None = None, lag: int = LAG,
                 token_fn: Callable | None = None):
        self.n_objects, self.delta_fn = n_objects, delta_fn
        self.program_ids, self.arg_fn = program_ids, arg_fn
        self.token_fn = token_fn
        self.lag = lag
        self.shape = (N_SLOTS, RAW_WIDTH)
        self._first_state: np.ndarray | None = None
        self._first_frame: np.ndarray | None = None
        self._ring: deque = deque(maxlen=3 * lag + 1)   # (t, state, frame), newest last
        self._album: deque = deque(maxlen=N_KEYFRAMES)  # (delta, key_state)
        self._hist: deque = deque(maxlen=N_HISTORY)     # (prog id, arg id, ok)
        self._dcache: dict[tuple[int, int], np.ndarray | None] = {}
        self._t = -1

    # driving ------------------------------------------------------------------------------------
    def reset(self, first_state: np.ndarray | None = None,
               first_frame: np.ndarray | None = None) -> None:
        """Start a new episode. `first_state` is the initial observation ("cover")."""
        self._first_state = None if first_state is None else self._flat(first_state)
        self._first_frame = None if first_frame is None else np.asarray(first_frame)
        self._ring.clear(), self._album.clear(), self._hist.clear(), self._dcache.clear()
        self._t = -1
        if self._first_state is not None or self._first_frame is not None:
            self.step(first_state, first_frame)

    def step(self, state: np.ndarray | None = None, frame: np.ndarray | None = None) -> None:
        """One control step: the state (object positions) and frame (image) observed at it."""
        self._t += 1
        self._ring.append((self._t,
                           None if state is None else self._flat(state),
                           None if frame is None else np.asarray(frame)))

    def parse_frame(self, frame: np.ndarray | None,
                    state: np.ndarray | None = None) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Split a raw-trace log entry into (state, frame) for step()/reset().

        The trace's two layouts (datasets/ntp_samples.py `_mem_frames`):
          - fused state row, 1-D: [obj_pos * valid (3N), valid (N), eef (3), grip (1)] — the
            positions are the first 3N values (invalid slots already zeroed);
          - image frame, ndim >= 2, with the fused row passed as `state` beside it.
        """
        n = 3 * self.n_objects
        if frame is not None and np.asarray(frame).ndim == 1:      # fused state row
            state, frame = (np.asarray(frame, np.float32)[:n] if state is None else state), None
        if state is not None:
            s = np.asarray(state, np.float32)
            state = s[:n].reshape(self.n_objects, 3) if s.ndim == 1 else s   # 1-D state = fused row
        return state, (None if frame is None else np.asarray(frame))

    def update_call(self, program: str, args: dict[str, Any] | None = None, ok: bool = True,
                    is_primitive: bool = False) -> None:
        """A program call returned. Primitives additionally append a keyframe pair
        (delta from `lag` steps earlier to the call's end, plus the end state)."""
        self._hist.append((self._pid(program), self._arg_id(program, args or {}),
                           float(bool(ok))))
        if not is_primitive:
            return
        key_state, _ = self._entry(self._t) if self._t >= 0 else (None, None)
        delta = self._delta(self._t - self.lag, self._t) if self._t >= 0 else None
        self._album.append((delta, key_state))

    # reading ------------------------------------------------------------------------------------
    def read(self) -> np.ndarray:
        """Current memory contents: (33, 769) float32, valid bit in the last column."""
        buf = np.zeros(self.shape, np.float32)
        sd = 3 * self.n_objects
        if self._first_state is not None:
            buf[0, :sd], buf[0, VALID_COL] = self._first_state, 1.0
        t = self._t
        if t >= 0:
            for slot, back in ((2, 2 * self.lag), (4, self.lag), (6, 0)):  # s(t-2L), s(t-L), s(t)
                s, _ = self._entry(t - back)
                if s is not None:
                    buf[slot, :sd], buf[slot, VALID_COL] = s, 1.0
            for slot, (u, v) in ((1, (t - 3 * self.lag, t - 2 * self.lag)),
                                (3, (t - 2 * self.lag, t - self.lag)),
                                (5, (t - self.lag, t))):
                d = self._delta(u, v)
                if d is not None:
                    buf[slot, :DELTA_DIM], buf[slot, VALID_COL] = d, 1.0
        for i, (d, s) in enumerate(self._album):
            if d is not None:
                buf[ALBUM_DELTA_SLOTS[i], :DELTA_DIM] = d
                buf[ALBUM_DELTA_SLOTS[i], VALID_COL] = 1.0
            if s is not None:
                buf[ALBUM_STATE_SLOTS[i], :sd] = s
                buf[ALBUM_STATE_SLOTS[i], VALID_COL] = 1.0
        for i, (pid, aid, ok) in enumerate(self._hist):
            buf[HISTORY_SLOTS[i], :3] = (pid, aid, ok)
            buf[HISTORY_SLOTS[i], VALID_COL] = 1.0
        return buf

    # internals ----------------------------------------------------------------------------------
    def _flat(self, state: np.ndarray) -> np.ndarray:
        s = np.asarray(state, np.float32).reshape(-1)
        if s.size != 3 * self.n_objects:
            raise ValueError(f"state has {s.size} values, expected 3*{self.n_objects}")
        return s

    def _entry(self, t: int) -> tuple[np.ndarray | None, np.ndarray | None]:
        """(state, frame) logged at step t, clamped into the available window."""
        if not self._ring:
            return None, None
        lo = self._ring[0][0]
        t = min(max(int(t), lo), self._t)                    # EvoMem clamps to the episode start
        _, s, f = self._ring[t - lo]
        return s, f

    def _delta(self, t_u: int, t_v: int) -> np.ndarray | None:
        """Cached D(t_u -> t_v) from the frozen encoder, or None if unavailable."""
        if (t_u, t_v) in self._dcache:
            return self._dcache[(t_u, t_v)]
        out = None
        if self.token_fn is not None:
            # cached tokens govern availability themselves (a miss = unavailable), so no pixel
            # check: replays may run without images at all (ntp.delta_cache, todo 5). Indices
            # resolve through the same clamp EvoMem applies to frames.
            lo = self._ring[0][0] if self._ring else 0
            u = min(max(int(t_u), lo), self._t)
            v = min(max(int(t_v), lo), self._t)
            d = self.token_fn(u, v)
            if d is not None:
                d = np.asarray(d, np.float32).reshape(-1)
                if d.size == DELTA_DIM:
                    out = d
        else:
            fu, fv = self._entry(t_u)[1], self._entry(t_v)[1]    # frames at both steps
            if fu is not None and fv is not None and self.delta_fn is not None:
                d = np.asarray(self.delta_fn(fu, fv), np.float32).reshape(-1)
                if d.size == DELTA_DIM:
                    out = d
        self._dcache[(t_u, t_v)] = out
        return out

    def _pid(self, program: str) -> int:
        if self.program_ids is None:
            return 0
        return int(self.program_ids[program] if isinstance(self.program_ids, dict)
                   else self.program_ids(program))

    def _arg_id(self, program: str, args: dict[str, Any]) -> int:
        return int(self.arg_fn(program, args)) if self.arg_fn is not None else 0


# ------------------------------------------------------------------------------------------------
# Learned slot projection (the model side)
# ------------------------------------------------------------------------------------------------

class SlotProjection(nn.Module):
    """Learned per-slot projection: raw memory rows (B, 33, 769) -> context (B, 1,089).

    State slots: Linear(3N -> 32), shared by all 9 state rows.
    Delta slots: Linear(768 -> 32), shared by all 8 delta rows.
    History:     Embedding(prog, 16) + Embedding(arg, 14) + ok one-hot (2) = 32.
    Each slot's 32 values are concatenated with its raw valid bit -> 33; all 33 slots
    flatten to the 1,089-value context that `NTP` concatenates into the core's first layer.

    Construct as `NTP(cfg, obs_encoder, context_encoder=SlotProjection(...))`; the memory
    side (`StateEvolutionMemory.read()`) supplies its input. `components` keeps one slot group
    active and zeroes the other two, so a model can be trained on that component alone.

    Args:
        components: `all` (default, the published recipe-v2 models) or one of `states`,
            `deltas`, `history`. Inactive slots are zeroed in the projected context, valid
            bits included, so the 1,089-value input and the parameter count stay unchanged.
    """

    def __init__(self, state_dim: int, n_programs: int, n_arg_ids: int,
                 components: str = "all"):
        super().__init__()
        if components not in ("all",) + COMPONENTS:
            raise ValueError(f"unknown memory components {components!r}")
        self.init_kwargs = dict(state_dim=state_dim, n_programs=n_programs,
                                n_arg_ids=n_arg_ids, components=components)
        self.state_dim = state_dim
        self.components = components
        keep = set(range(N_SLOTS)) if components == "all" else set(COMPONENT_SLOTS[components])
        self.inactive_slots = [i for i in range(N_SLOTS) if i not in keep]
        self.out_dim = CONTEXT_DIM
        self.state_proj = nn.Linear(state_dim, SLOT_VALUES - 1)
        self.delta_proj = nn.Linear(DELTA_DIM, SLOT_VALUES - 1)
        self.prog_emb = nn.Embedding(n_programs, 16)
        self.arg_emb = nn.Embedding(n_arg_ids, 14)
        self.register_buffer("state_mean", torch.zeros(state_dim))
        self.register_buffer("state_std", torch.ones(state_dim))
        self.register_buffer("delta_mean", torch.zeros(DELTA_DIM))
        self.register_buffer("delta_std", torch.ones(DELTA_DIM))

    def set_normalization(self, states, deltas=None, min_std: float = 1e-2):
        """Fit per-dimension mean/std on (K, 3N) object positions and (K, 768) deltas.
        Deltas may be None while no cached tokens exist yet (their std stays 1)."""
        s = torch.as_tensor(np.asarray(states, np.float32).reshape(-1, self.state_dim))
        self.state_mean.copy_(s.mean(0))
        self.state_std.copy_(s.std(0).clamp(min=min_std))
        if deltas is not None:
            d = torch.as_tensor(np.asarray(deltas, np.float32).reshape(-1, DELTA_DIM))
            self.delta_mean.copy_(d.mean(0))
            self.delta_std.copy_(d.std(0).clamp(min=min_std))

    def forward(self, ctx: torch.Tensor) -> torch.Tensor:
        B = ctx.shape[0]
        valid = ctx[..., VALID_COL:VALID_COL + 1]                       # (B, 33, 1)
        emb = ctx.new_zeros(B, N_SLOTS, SLOT_VALUES - 1)
        states = ctx[:, list(STATE_SLOTS), :self.state_dim]
        deltas = ctx[:, list(DELTA_SLOTS), :DELTA_DIM]
        hist = ctx[:, list(HISTORY_SLOTS), :3].round().long()          # (prog, arg, ok)
        emb[:, list(STATE_SLOTS)] = self.state_proj((states - self.state_mean) / self.state_std)
        emb[:, list(DELTA_SLOTS)] = self.delta_proj((deltas - self.delta_mean) / self.delta_std)
        ok = F.one_hot(hist[..., 2], 2).float()
        emb[:, list(HISTORY_SLOTS)] = torch.cat(
            [self.prog_emb(hist[..., 0]), self.arg_emb(hist[..., 1]), ok], -1)
        out = torch.cat([emb, valid], -1)                                # (B, 33, 33)
        if self.inactive_slots:
            mask = out.new_ones((1, N_SLOTS, 1))
            mask[:, self.inactive_slots, :] = 0
            out = out * mask                                             # isolate one component
        return out.flatten(1)                                            # (B, 1,089)