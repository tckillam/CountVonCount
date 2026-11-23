"""
ntp_samples.py: derive training samples from a RAW-TRACE file (see collect_ntp.py and
DatasetFormatSuggestion.md). Works for every NTP task (stacking, sorting, cleanup) and any raw trace.

The raw trace is the single source of truth. A samples file holds only INDEX CARDS: one card per program call,
pointing back into the raw trace. No observation features are baked in. Each model builds its own observation
view from the raw arrays when a sample is read:

  NTPSamples            baseline NTP. Frame = [obj_i - eef for each slot (3N), eef xyz (3), grip (1)] = 3N+4
                        (matches ntp/data.py object_state_frames; invalid slots are zeroed). Own program and
                        mode vocabulary (NTP_PROGRAMS / NTP_MODES), scope labels, spec stride.
  CountVonCountSamples  object positions + valid bits for the per-object encoder, robot state, program history,
                        and a memory context built on the fly by a memory factory (ntp.memory.Memory protocol:
                        reset(first_frame) / update(frames, api, args) / read()). Nothing about memory is stored.

    python ntp_samples.py stack_train.h5            # -> stack_train_samples.h5 (index cards) + summary
    python -c "from ntp_samples import build_samples_h5; print(build_samples_h5('stack_train.h5'))"

Card (one row per call C made by parent P; all int64):
    ep_id                   index into the samples file's `ep_names` (episode group names in the trace)
    spec_start, spec_end    P's window in raw frames, INCLUSIVE: frames[spec_end] is the state P left behind
    state_t                 frame at which C starts
    prog_in, prog_out       program ids of P and C in PROGRAMS (the raw-trace vocabulary), never event indices
    eop                     1 on P's last child (P returns after it)
    scope_start, scope_end  C's window relative to spec_start, inclusive
    is_api                  C is a robot API (APIS); views give scope targets only for non-API children
    arg_obj, arg_mode       move_to args as ids: slot index into obj_keys, index into MODES; -1 if absent
    event_in, event_out     event indices of P and C in the trace (join key for events/ok etc.)
    depth, child_idx, n_children

Notes
- Zero-length calls (e.g. a move_to already within tolerance) take no steps; they are dropped (min_len=1)
  because their input would equal the next sibling's input. EOP is computed after dropping.
- Spec stride is a view parameter (the cards are stride-free). The window is subsampled with its first and
  last frame kept, and the scope is mapped onto the subsampled window.
- Padded spec steps and API samples get scope label IGNORE (-100, ignored by cross_entropy).
"""
import json
import os
import sys
from collections import OrderedDict

import h5py
import numpy as np

# Raw-trace vocabularies. Ids are written into raw traces, so these lists are APPEND-ONLY.
PROGRAMS = [
    # NTP block stacking (collect.py / collect_ntp.py)
    "block_stacking", "pick_and_place", "pick", "place", "move_to", "grip", "release",
    # counting tasks (collect_memory.py)
    "press_button", "press", "lift_bowl", "grasp", "lift", "pour_pepper", "shake", "place_left", "home",
    # NTP object sorting and table clean-up (collect_ntp.py)
    "object_sorting", "table_cleanup", "pick_and_drop", "drop",
]
MODES = ["above", "at", "stack", "safe",                       # NTP tasks (+ "over" for drop)
         "press", "up", "over", "shake", "left_above", "left_at"]  # counting
PROG_ID = {p: i for i, p in enumerate(PROGRAMS)}
MODE_ID = {m: i for i, m in enumerate(MODES)}
APIS = ("move_to", "grip", "release", "home")   # robot APIs (leaf calls)

# Baseline NTP vocabulary for the three NTP tasks. The first 7 ids match
# ntp.programs.block_stacking_programs on the ntp branch; sorting / clean-up programs follow.
NTP_PROGRAMS = ["block_stacking", "pick_and_place", "pick", "place", "move_to", "grip", "release",
                "object_sorting", "table_cleanup", "pick_and_drop", "drop"]
NTP_MODES = ["above", "at", "stack", "safe", "over"]

SCOPE = {"start": 0, "end": 1, "inside": 2, "outside": 3}
IGNORE = -100
CARD_KEYS = ("ep_id", "spec_start", "spec_end", "state_t", "prog_in", "prog_out", "eop",
             "scope_start", "scope_end", "is_api", "arg_obj", "arg_mode",
             "event_in", "event_out", "depth", "child_idx", "n_children")
SAMPLES_FORMAT = "index_cards_v1"


# ---------------------------------------------------------------------------------------------------------------
# Helpers shared by the views
# ---------------------------------------------------------------------------------------------------------------

def scope_labels(length, s, e):
    """Start/End/Inside/Outside labels for the inclusive window [s, e] of a `length`-step spec
    (same as ntp/model.py scope_labels; a one-step window is labelled Start)."""
    if not 0 <= s <= e < length:
        raise ValueError(f"bad window [{s}, {e}] for length {length}")
    lab = np.full(length, SCOPE["outside"], dtype=np.int64)
    lab[s + 1:e] = SCOPE["inside"]
    lab[e] = SCOPE["end"]
    lab[s] = SCOPE["start"]
    return lab


def subsample_index(T, stride):
    """Frames kept when a window of T frames is subsampled with `stride` (first and last always kept)."""
    return np.unique(np.r_[np.arange(0, T, max(int(stride), 1)), T - 1])


def to_spec_window(idx, start, end):
    """Map an inclusive raw window [start, end] to the smallest covering window of subsampled indices."""
    a = int(np.searchsorted(idx, start, "right") - 1)
    b = int(min(np.searchsorted(idx, end, "left"), len(idx) - 1))
    return max(a, 0), max(a, b)


def ntp_frames(obj_pos, obj_valid, eef_pos, grip):
    """Baseline NTP observation view, (T, 3N+4): [obj_i - eef (3N, zero for invalid slots), eef xyz, grip]."""
    rel = (obj_pos - eef_pos[:, None, :]) * obj_valid[..., None]
    return np.concatenate([rel.reshape(len(rel), -1), eef_pos, grip[:, None]], axis=1).astype(np.float32)


def _s(x):
    return x.decode() if isinstance(x, bytes) else str(x)


# ---------------------------------------------------------------------------------------------------------------
# Building index cards
# ---------------------------------------------------------------------------------------------------------------

def episode_cards(g, min_len=1):
    """Index cards for one raw-trace episode group."""
    ev = g["events"]
    names = [_s(n) for n in ev["name"][:]]
    args = [json.loads(_s(a)) for a in ev["args"][:]]
    parent, start, end, depth = ev["parent"][:], ev["start"][:], ev["end"][:], ev["depth"][:]
    obj_keys = _s(g.attrs["obj_keys"]).split(",")

    keep = (end - start) >= min_len
    kids = {}
    for i in range(len(names)):
        if keep[i] and parent[i] >= 0:
            kids.setdefault(int(parent[i]), []).append(i)

    rows = []
    for p, cs in kids.items():
        for k, c in enumerate(cs):
            a_obj = a_mode = -1
            if names[c] == "move_to":
                if "obj" in args[c]:
                    a_obj = obj_keys.index(args[c]["obj"])
                if "mode" in args[c]:
                    a_mode = MODE_ID[args[c]["mode"]]
            rows.append(dict(
                spec_start=int(start[p]), spec_end=int(end[p]), state_t=int(start[c]),
                prog_in=PROG_ID[names[p]], prog_out=PROG_ID[names[c]], eop=int(k == len(cs) - 1),
                scope_start=int(start[c] - start[p]), scope_end=int(end[c] - start[p]),
                is_api=int(names[c] in APIS), arg_obj=a_obj, arg_mode=a_mode,
                event_in=p, event_out=c, depth=int(depth[c]), child_idx=k, n_children=len(cs)))
    rows.sort(key=lambda r: (r["state_t"], r["depth"]))
    return rows


def _rel_trace_path(trace_path, out_path):
    try:
        return os.path.relpath(os.path.abspath(trace_path), os.path.dirname(os.path.abspath(out_path)))
    except ValueError:  # different drives on Windows
        return os.path.abspath(trace_path)


def build_samples_h5(trace_path, out_path=None, min_len=1, success_only=True):
    """Write index cards for every program call in a raw-trace file. Returns a summary dict."""
    out_path = out_path or trace_path.replace(".h5", "_samples.h5")
    rows_all, ep_names, ep_task, ep_split = [], [], [], []
    with h5py.File(trace_path, "r") as f:
        trace_attrs = dict(f.attrs)
        for k in sorted(f):
            g = f[k]
            if not isinstance(g, h5py.Group) or "events" not in g:
                continue
            if success_only and not g.attrs.get("success", True):
                continue
            ep_id = len(ep_names)
            ep_names.append(k)
            ep_task.append(_s(g.attrs.get("task_id", "")))
            ep_split.append(_s(g.attrs.get("split", "")))
            for r in episode_cards(g, min_len):
                r["ep_id"] = ep_id
                rows_all.append(r)
    if not rows_all:
        raise ValueError(f"no samples found in {trace_path}")
    with h5py.File(out_path, "w") as o:
        for key in CARD_KEYS:
            o.create_dataset(key, data=np.array([r[key] for r in rows_all], dtype=np.int64), compression="gzip")
        o.create_dataset("ep_names", data=np.array(ep_names, dtype="S"))
        o.create_dataset("ep_task_id", data=np.array(ep_task, dtype="S"))
        o.create_dataset("ep_split", data=np.array(ep_split, dtype="S"))
        o.attrs.update(format=SAMPLES_FORMAT, trace_file=_rel_trace_path(trace_path, out_path),
                       trace_format=_s(trace_attrs.get("format", "")), programs=json.dumps(PROGRAMS),
                       modes=json.dumps(MODES), apis=json.dumps(APIS), scope=json.dumps(SCOPE), min_len=min_len)
    counts = {}
    for r in rows_all:
        n = PROGRAMS[r["prog_out"]]
        counts[n] = counts.get(n, 0) + 1
    return dict(out=out_path, episodes=len(ep_names), samples=len(rows_all), calls_by_program=counts)


# ---------------------------------------------------------------------------------------------------------------
# Raw-trace reader
# ---------------------------------------------------------------------------------------------------------------

class RawTrace:
    """Lazy reader for a raw-trace file. Small per-step state arrays and the event table are cached per
    episode; images are read from disk on demand. Safe to use in DataLoader workers (reopens per process)."""

    def __init__(self, path):
        self.path = path
        self._f, self._pid, self._eps = None, None, {}

    def __getstate__(self):
        return dict(path=self.path, _f=None, _pid=None, _eps={})

    @property
    def f(self):
        if self._f is None or self._pid != os.getpid():
            self._f, self._pid = h5py.File(self.path, "r"), os.getpid()
        return self._f

    def episode(self, name):
        """dict(obj_pos (T+1,N,3), obj_valid (T+1,N), eef_pos (T+1,3), grip (T+1,), obj_keys, events)."""
        if name not in self._eps:
            g = self.f[name]
            obj = g["obj_pos"][:].astype(np.float32)
            valid = g["obj_valid"][:].astype(bool) if "obj_valid" in g else np.ones(obj.shape[:2], bool)
            ev = g["events"]
            names = ev["name"][:]
            ok = ev["ok"][:] if "ok" in ev else np.ones(len(names), bool)   # traces before the ok field
            events = [dict(name=_s(n), args=json.loads(_s(a)), parent=int(p), depth=int(d), start=int(s),
                           end=int(e), ok=bool(k))
                      for n, a, p, d, s, e, k in zip(names, ev["args"][:], ev["parent"][:], ev["depth"][:],
                                                    ev["start"][:], ev["end"][:], ok)]
            self._eps[name] = dict(obj_pos=obj, obj_valid=valid,
                                   eef_pos=g["eef_pos"][:].astype(np.float32),
                                   grip=g["grip"][:].astype(np.float32),
                                   obj_keys=_s(g.attrs["obj_keys"]).split(","), events=events)
        return self._eps[name]

    def has_images(self, name):
        return "image" in self.f[name]

    def images(self, name, idx=None):
        """Frames `idx` (int or increasing index array; None = all) of the agentview stream, uint8."""
        d = self.f[name]["image"]
        return d[:] if idx is None else d[idx]

    def close(self):
        if self._f is not None:
            self._f.close()
            self._f = None


# ---------------------------------------------------------------------------------------------------------------
# Views
# ---------------------------------------------------------------------------------------------------------------

class _CardsView:
    """Common base: loads the cards and resolves the raw trace they point into."""

    def __init__(self, samples_path, trace_path=None, spec_stride=1):
        with h5py.File(samples_path, "r") as o:
            if _s(o.attrs.get("format", "")) != SAMPLES_FORMAT:
                raise ValueError(f"{samples_path} is not an index-card samples file; rebuild it with "
                                 f"build_samples_h5(<raw trace>)")
            self.d = {k: o[k][:] for k in CARD_KEYS}
            self.ep_names = [_s(n) for n in o["ep_names"][:]]
            trace_file = _s(o.attrs["trace_file"])
        if trace_path is None:
            trace_path = trace_file if os.path.isabs(trace_file) else \
                os.path.join(os.path.dirname(os.path.abspath(samples_path)), trace_file)
        self.trace = RawTrace(trace_path)
        self.spec_stride = spec_stride
        self.n = len(self.d["ep_id"])

    def __len__(self):
        return self.n

    def _card(self, i):
        return {k: int(v[i]) for k, v in self.d.items()}

    def _window(self, c):
        """Raw frame indices of the (strided) spec window, and the child's scope on it (None for APIs)."""
        rel = subsample_index(c["spec_end"] - c["spec_start"] + 1, self.spec_stride)
        scope = None if c["is_api"] else to_spec_window(rel, c["scope_start"], c["scope_end"])
        return c["spec_start"] + rel, scope

    @staticmethod
    def _scope_fields(L, scope):
        if scope is None:
            return dict(has_scope=False, scope_start=-1, scope_end=-1,
                        scope_labels=np.full(L, IGNORE, np.int64))
        return dict(has_scope=True, scope_start=scope[0], scope_end=scope[1],
                    scope_labels=scope_labels(L, *scope))


class NTPSamples(_CardsView):
    """Baseline NTP view (torch Dataset-compatible: __len__ / __getitem__).

    Item: spec (L, 3N+4), state (3N+4,), prog_in / prog_out (NTP_PROGRAMS ids), eop, scope fields
    (non-API children only), arg_obj (slot id) / arg_mode (NTP_MODES id) with -1 when absent."""

    def __init__(self, samples_path, trace_path=None, spec_stride=1, programs=NTP_PROGRAMS, modes=NTP_MODES):
        super().__init__(samples_path, trace_path, spec_stride)
        self.programs, self.modes = list(programs), list(modes)
        self._frames = {}

    def frames(self, ep):
        if ep not in self._frames:
            e = self.trace.episode(ep)
            self._frames[ep] = ntp_frames(e["obj_pos"], e["obj_valid"], e["eef_pos"], e["grip"])
        return self._frames[ep]

    def __getitem__(self, i):
        c = self._card(i)
        F = self.frames(self.ep_names[c["ep_id"]])
        idx, scope = self._window(c)
        mode = MODES[c["arg_mode"]] if c["arg_mode"] >= 0 else None
        return dict(
            spec=F[idx], state=F[c["state_t"]],
            prog_in=self.programs.index(PROGRAMS[c["prog_in"]]),
            prog_out=self.programs.index(PROGRAMS[c["prog_out"]]),
            eop=c["eop"], is_api=bool(c["is_api"]),
            arg_obj=c["arg_obj"], arg_mode=self.modes.index(mode) if mode else -1,
            **self._scope_fields(len(idx), scope))


def replay_memory(memory, frames, events, ts, states=None):
    """Drive a Memory through an episode's API calls; return {t: memory.read()} for each t in `ts`.
    Same semantics as ntp/data.py _replay_memory: a sample at frame t sees every API call with end <= t.

    `frames` are the per-step images, or the fused state rows of `_state_rows` in state mode; `states`
    (optional) are those fused rows passed alongside image frames so state-based memories keep their
    object rows in image mode. Memories with `step`/`update_call` (ntp.memory protocol, v2) are driven
    one control step at a time; legacy v1 memories (reset/update/read only) get the original
    per-call `update()` batches, which ignore `states` and the `ok` flag."""
    if not hasattr(memory, "step"):                    # v1 memory: original per-call batch driving
        memory.reset(frames[0])
        apis = sorted((e for e in events if e["name"] in APIS), key=lambda e: e["end"])
        out, a, last = {}, 0, 0
        for t in sorted(set(ts)):
            while a < len(apis) and apis[a]["end"] <= t:
                e = apis[a]
                memory.update(frames[last + 1:e["end"] + 1] if e["end"] > last else frames[e["end"]:e["end"] + 1],
                              e["name"], e["args"])
                last, a = max(last, e["end"]), a + 1
            out[t] = np.asarray(memory.read(), np.float32)
        return out

    def split(f, s):                                   # logged entry -> (state, frame) for step()
        return memory.parse_frame(f, s) if hasattr(memory, "parse_frame") else \
            ((s, np.asarray(f)) if np.asarray(f).ndim >= 2 else (f, None))

    memory.reset(*split(frames[0], None if states is None else states[0]))
    order = sorted(range(len(events)), key=lambda i: (events[i]["end"], -i))   # children first
    out, ptr, last = {}, 0, 0

    def is_noop(e):                                    # zero-step calls: two targets for one input
        return e["name"] in APIS and e["end"] == e["start"]

    while ptr < len(order) and events[order[ptr]]["end"] <= 0:                 # degenerate empty calls
        e = events[order[ptr]]
        if not is_noop(e):
            memory.update_call(e["name"], e["args"], ok=e.get("ok", True),
                               is_primitive=e["name"] in APIS)
        ptr += 1
    for t in sorted(set(ts)):
        for u in range(last + 1, t + 1):               # one step per control step...
            memory.step(*split(frames[u], None if states is None else states[u]))
            while ptr < len(order) and events[order[ptr]]["end"] <= u:  # ...draining finished calls
                e = events[order[ptr]]
                if not is_noop(e):
                    memory.update_call(e["name"], e["args"], ok=e.get("ok", True),
                                       is_primitive=e["name"] in APIS)
                ptr += 1
        last = t
        out[t] = np.asarray(memory.read(), np.float32)
    return out


class CountVonCountSamples(_CardsView):
    """CountVonCount view. Item:
        spec_obj (L, N, 3), spec_valid (L, N), spec_robot (L, 4)   per-object encoder input over the spec window
        state_obj (N, 3), state_valid (N,), state_robot (4,)        robot = [eef xyz, grip]
        prog_in / prog_out (PROGRAMS ids), eop, scope fields, arg_obj / arg_mode (MODES id)
        prog_history (H,)   PROGRAMS ids of every non-empty call that finished by state_t, in finishing order
        context             memory_factory().read() after replaying the episode up to state_t (shape (0,) if no factory)
        image               (S, S, 3) uint8 frame at state_t (only with with_image=True)

    memory_factory: zero-arg callable returning an object with the ntp.memory.Memory protocol. Its frames are
    the agentview images when memory_frames="image", or [obj_pos*valid, valid, eef, grip] per step when "state"
    ("auto" = image if the trace has them). Replays are cached for the `cache_eps` most recent episodes, so
    iterate episode-by-episode (e.g. group a batch sampler by ep_id) when memory is expensive."""

    def __init__(self, samples_path, trace_path=None, spec_stride=1, memory_factory=None,
                 memory_frames="auto", with_image=False, cache_eps=4):
        super().__init__(samples_path, trace_path, spec_stride)
        self.memory_factory, self.memory_frames = memory_factory, memory_frames
        self.with_image, self.cache_eps = with_image, cache_eps
        self._ctx = OrderedDict()
        self._ts = {}
        for ep_id, t in zip(self.d["ep_id"], self.d["state_t"]):
            self._ts.setdefault(int(ep_id), []).append(int(t))

    def _state_rows(self, ep, e):
        """Fused per-step state rows [obj_pos * valid (3N), valid (N), eef (3), grip (1)], (T+1, 4N+4)."""
        T = len(e["obj_pos"])
        return np.concatenate([(e["obj_pos"] * e["obj_valid"][..., None]).reshape(T, -1),
                               e["obj_valid"].astype(np.float32), e["eef_pos"], e["grip"][:, None]], axis=1)

    def _mem_frames(self, ep, e):
        use_img = self.memory_frames == "image" or (self.memory_frames == "auto" and self.trace.has_images(ep))
        if use_img:
            return self.trace.images(ep)
        return self._state_rows(ep, e)

    def context(self, ep_id, t):
        if self.memory_factory is None:
            return np.zeros(0, np.float32)
        if ep_id not in self._ctx:
            ep = self.ep_names[ep_id]
            e = self.trace.episode(ep)
            use_img = self.memory_frames == "image" or (self.memory_frames == "auto" and self.trace.has_images(ep))
            frames = self.trace.images(ep) if use_img else self._state_rows(ep, e)
            # image mode: pass the fused state rows beside the frames so state-based memories
            # (ntp.evomem) keep their object rows; memories that don't use them ignore the kwarg
            states = self._state_rows(ep, e) if use_img else None
            self._ctx[ep_id] = replay_memory(self.memory_factory(), frames, e["events"],
                                             self._ts[ep_id], states=states)
            while len(self._ctx) > self.cache_eps:
                self._ctx.popitem(last=False)
        self._ctx.move_to_end(ep_id)
        return self._ctx[ep_id][t]

    def __getitem__(self, i):
        c = self._card(i)
        ep = self.ep_names[c["ep_id"]]
        e = self.trace.episode(ep)
        idx, scope = self._window(c)
        t = c["state_t"]
        robot = np.concatenate([e["eef_pos"], e["grip"][:, None]], axis=1)
        done = sorted((ev for ev in e["events"] if ev["end"] <= t and ev["end"] > ev["start"]),
                      key=lambda ev: (ev["end"], -ev["depth"]))   # a child finishes before its parent
        item = dict(
            spec_obj=e["obj_pos"][idx], spec_valid=e["obj_valid"][idx], spec_robot=robot[idx],
            state_obj=e["obj_pos"][t], state_valid=e["obj_valid"][t], state_robot=robot[t],
            prog_in=c["prog_in"], prog_out=c["prog_out"], eop=c["eop"], is_api=bool(c["is_api"]),
            arg_obj=c["arg_obj"], arg_mode=c["arg_mode"],
            prog_history=np.array([PROG_ID[ev["name"]] for ev in done], np.int64),
            context=self.context(c["ep_id"], t),
            **self._scope_fields(len(idx), scope))
        if self.with_image:
            item["image"] = self.trace.images(ep, t)
        return item


# ---------------------------------------------------------------------------------------------------------------
# Batching
# ---------------------------------------------------------------------------------------------------------------

_SPEC_KEYS = ("spec", "spec_obj", "spec_valid", "spec_robot")


def collate_pad(batch):
    """Batch items from either view; returns numpy arrays (wrap with torch.from_numpy).
    Spec sequences are zero-padded with `spec_mask`; padded scope labels are IGNORE (-100);
    `prog_history` is padded with -1 and gets `history_mask`."""
    B = len(batch)
    L = max(len(b["scope_labels"]) for b in batch)
    out = dict(spec_mask=np.zeros((B, L), bool), scope_labels=np.full((B, L), IGNORE, np.int64))
    for k in _SPEC_KEYS:
        if k in batch[0]:
            x = batch[0][k]
            out[k] = np.zeros((B, L, *x.shape[1:]), x.dtype)
    for i, b in enumerate(batch):
        n = len(b["scope_labels"])
        out["spec_mask"][i, :n], out["scope_labels"][i, :n] = True, b["scope_labels"]
        for k in _SPEC_KEYS:
            if k in b:
                out[k][i, :n] = b[k]
    if "prog_history" in batch[0]:
        H = max(1, max(len(b["prog_history"]) for b in batch))
        out["prog_history"] = np.full((B, H), -1, np.int64)
        out["history_mask"] = np.zeros((B, H), bool)
        for i, b in enumerate(batch):
            h = len(b["prog_history"])
            out["prog_history"][i, :h], out["history_mask"][i, :h] = b["prog_history"], True
    for k in batch[0]:
        if k not in out and k not in _SPEC_KEYS:
            out[k] = np.stack([np.asarray(b[k]) for b in batch])
    return out


if __name__ == "__main__":
    print(build_samples_h5(sys.argv[1], *(sys.argv[2:3])))
