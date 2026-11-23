"""Expert execution traces -> NTP training samples.

Input format matches `datasets/collect.py` (origin/datasets branch): one HDF5 group per episode with
per-step logs (`obj_pos`, `eef_pos`, `grip`, optionally `image`) and an `events` group describing
every program call as (name, args, parent, depth, start, end), where `start` is the step index at
which the call began and `end` the step index right after it returned (so `frames[end]` is the
state the call left behind).

Every non-primitive call E with children C_1..C_k yields k training samples, one per child:

    input:  program = E, spec = E's window of the demonstration, state = frames[C_j.start]
    target: next program = C_j
            EOP          = (j == k)                         # return after this child (paper Fig. 3)
            scope        = C_j's window inside E's window   # only if C_j is non-primitive
            API args     = C_j.args                         # only if C_j is primitive

The demonstration ("task spec") is a sequence of frames from an expert run of the same task. By
default it is the executed episode itself; `pair="task"` instead uses a *different* episode of
the same task with the same call structure, so the model can't rely on spec and state coinciding.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from .memory import Memory, NullMemory
from .model import scope_labels
from .programs import ProgramSet


@dataclass
class Event:
    name: str
    args: dict[str, Any]
    parent: int
    start: int
    end: int
    children: list[int] = field(default_factory=list)
    ok: bool = True                        # per-call success flag (`events/ok`, NEW format)


@dataclass
class Episode:
    frames: np.ndarray                      # (T, F) observation frames, one per logged step
    events: list[Event]                     # in call order; parent indices refer to this list
    task_id: str = ""
    memory_frames: np.ndarray | None = None  # (T, H, W, 3) per-step images, for delta tokens
    states: np.ndarray | None = None        # (T, N, 3) raw object positions, for the memory
    seed: int | None = None                 # trace's RNG seed (with task_id, identifies the episode)

    def __post_init__(self):
        for e in self.events:
            e.children.clear()
        for i, e in enumerate(self.events):
            if e.parent >= 0:
                self.events[e.parent].children.append(i)
        roots = [i for i, e in enumerate(self.events) if e.parent < 0]
        if len(roots) != 1:
            raise ValueError(f"episode must have exactly one root call, found {len(roots)}")
        self.root = roots[0]

    def signature(self) -> tuple:
        """Call structure, used to pair an episode with a spec demo of the same shape."""
        return tuple((e.name, e.parent) for e in self.events)

    def instance(self) -> tuple:
        """The task instance: every non-primitive call with its arguments (which objects go where, in which
        order). Two demos of one instance differ only in the object layout."""
        return tuple((e.name, json.dumps(e.args, sort_keys=True)) for e in self.events if e.name not in PRIMITIVES)


# ------------------------------------------------------------------------------------------------
# Frames
# ------------------------------------------------------------------------------------------------

def object_state_frames(obj_pos: np.ndarray, eef_pos: np.ndarray, grip: np.ndarray) -> np.ndarray:
    """Paper's state representation: object positions relative to the gripper, plus robot state.

    obj_pos (T, N, 3), eef_pos (T, 3), grip (T,) -> (T, 3N + 4) laid out as
    [obj_0 - eef, ..., obj_{N-1} - eef, eef, grip], matching ObjectStateEncoder(N, 3, robot_dim=4).
    """
    rel = obj_pos - eef_pos[:, None, :]
    return np.concatenate([rel.reshape(len(rel), -1), eef_pos, grip[:, None]], -1).astype(np.float32)


def subsample_index(T: int, stride: int) -> np.ndarray:
    """Timesteps kept when a demo of length T is subsampled with `stride` (last frame always kept)."""
    return np.unique(np.r_[np.arange(0, T, stride), T - 1])


def to_spec_window(idx: np.ndarray, start: int, end: int) -> tuple[int, int]:
    """Map a raw-time window [start, end] to the smallest covering window of subsampled indices."""
    a = int(np.searchsorted(idx, start, "right") - 1)
    b = int(min(np.searchsorted(idx, end, "left"), len(idx) - 1))
    return max(a, 0), max(a, b)


# ------------------------------------------------------------------------------------------------
# Loading
# ------------------------------------------------------------------------------------------------

PRIMITIVES = ("move_to", "grip", "release", "home")


def _reindex(events: Sequence[Event], keep: Sequence[int], replace: dict[int, Event] | None = None) -> list[Event]:
    """Keep events[keep] (in order), re-indexing parents. `replace` maps an old index to the event that takes
    its place (its parent is still an old index). Parents of kept events must themselves be kept.
    Carries the events' `ok` flags through."""
    replace = replace or {}
    new = {old: k for k, old in enumerate(keep)}
    out = []
    for i in keep:
        e = replace.get(i, events[i])
        out.append(Event(e.name, e.args, new[e.parent] if e.parent >= 0 else -1, e.start, e.end, ok=e.ok))
    return out


def drop_noop_calls(events: Sequence[Event], primitives: Sequence[str] = PRIMITIVES) -> list[Event]:
    """Remove primitive calls that took zero sim steps (start == end), re-indexing parents.

    Such a call found its target already satisfied (e.g. move_to(cube, above) right after move_to(cube, safe),
    when the safe height is within tolerance of "above"), so it changed nothing. Keeping it gives NTP two
    targets for one input (the no-op call, then the next call, from the same state) and a reactive policy
    repeats the no-op forever. Dropped, the target from that state is simply the next real call.
    """
    return _reindex(events, [i for i, e in enumerate(events) if not (e.name in primitives and e.end == e.start)])


MERGE_KINDS = ("stacking", "sorting", "cleanup")   # task kinds whose consecutive moves are merged by default


def merge_moves(events: Sequence[Event]) -> list[Event]:
    """Fold each run of consecutive move_to calls on the same object, under the same parent, into one call
    with the run's last mode (spanning the whole run), re-indexing parents.

    The paper's API is pick = move_to(obj), grip; the approach is part of the API. Our expert spells it out
    (safe -> above -> at), and for small objects "after safe" and "after above" are nearly the same state
    with different next calls, which a reactive core can't tell apart. Merged, the NTP tasks become
        pick  = [release], move_to(obj, at), grip, move_to(obj, safe)
        place = move_to(dest, stack), release, move_to(dest, safe)
        drop  = move_to(dest, over),  release, move_to(dest, safe)
    and the rollout (ntp.rollout.SimRobot, merged=True) expands each merged call back into the expert's moves.
    Not for the counting tasks: there press = move_to(button, press), move_to(button, above) is the count.
    Only primitive runs are merged, so no merged event has children. The merged call's ok is the run's
    last segment's.
    """
    keep, replace = [], {}
    head = None              # index of the first move_to of the run that events[i - 1] belongs to
    for i, e in enumerate(events):
        # Primitives have no children, so consecutive sibling calls are adjacent in call order.
        if (e.name == "move_to" and head is not None and events[head].parent == e.parent
                and events[head].args.get("obj") == e.args.get("obj")):
            h = events[head]
            replace[head] = Event("move_to", dict(h.args, mode=e.args.get("mode")), h.parent,
                                  h.start, e.end, ok=e.ok)
            continue
        keep.append(i)
        head = i if e.name == "move_to" else None
    return _reindex(events, keep, replace)


def load_h5_episodes(path: str, frame_fn: Callable[..., np.ndarray] = object_state_frames,
                     success_only: bool = True, want_images: bool = True, drop_noops: bool = True,
                     merge: bool | None = None) -> tuple[list[Episode], list[str]]:
    """Load episodes written by datasets/collect.py. `path` may be a single file, a directory
    (every *.h5 raw trace in sorted order = the canonical episode order that ntp/delta_cache.py
    mirrors) or a glob. Returns (episodes, object_names).

    drop_noops: remove zero-step primitive calls (see `drop_noop_calls`).
    merge: fold consecutive same-object moves (see `merge_moves`); None = on for the NTP task kinds
    (`MERGE_KINDS`, from the file / episode attr task_kind), off otherwise."""
    import glob
    import os

    import h5py

    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "*.h5")))
    elif any(c in path for c in "*?["):
        files = sorted(glob.glob(path))
    else:
        files = [path]

    episodes, obj_keys = [], None
    for file_path in files:
        with h5py.File(file_path, "r") as f:
            if "format" in f.attrs and str(f.attrs["format"]) not in ("raw_trace_v1", "cvc_v1"):
                print(f"load_h5_episodes: skipping {file_path} (format {f.attrs['format']})")
                continue
            for key in sorted(f.keys()):
                g = f[key]
                if success_only and not g.attrs.get("success", True):
                    continue
                keys = str(g.attrs["obj_keys"]).split(",")
                if obj_keys is None:
                    obj_keys = keys
                elif keys != obj_keys:
                    raise ValueError(f"{key}: object keys {keys} differ from {obj_keys}")
                ev = g["events"]
                names = [n.decode() if isinstance(n, bytes) else str(n) for n in ev["name"][()]]
                args = [json.loads(a.decode() if isinstance(a, bytes) else a) for a in ev["args"][()]]
                oks = ev["ok"][()] if "ok" in ev else [True] * len(names)   # NEW format: per-call flag
                events = [Event(n, a, int(p), int(s), int(e), ok=bool(o)) for
                          n, a, p, s, e, o in zip(names, args, ev["parent"][()], ev["start"][()],
                                                  ev["end"][()], oks)]
                kind = str(f.attrs.get("task_kind") or g.attrs.get("task_kind") or "")
                do_merge = merge if merge is not None else kind in MERGE_KINDS
                if do_merge:
                    events = merge_moves(events)
                if drop_noops:
                    events = drop_noop_calls(events)
                obj_pos, eef_pos = g["obj_pos"][()], g["eef_pos"][()]
                # Absent / padded slots: `obj_valid` in raw traces (collect_ntp.py), all-zero positions in the
                # older format (collect_memory.py). Put them at the gripper so their relative offset is 0.
                valid = g["obj_valid"][()] if "obj_valid" in g else np.any(obj_pos != 0, axis=-1)
                frames = frame_fn(np.where(valid[..., None], obj_pos, eef_pos[:, None, :]),
                                  eef_pos, g["grip"][()])
                images = g["image"][()] if want_images and "image" in g else None  # only with --images
                episodes.append(Episode(frames, events, task_id=str(g.attrs.get("task_id", key)),
                                        memory_frames=images,
                                        states=np.where(valid[..., None], obj_pos, 0).astype(np.float32),
                                        seed=int(g.attrs["seed"]) if "seed" in g.attrs else None))
                # ^ memory states: raw positions, invalid slots zeroed (matches the fused state rows
                #   of datasets/ntp_samples.py so both driving paths feed the memory identically)
    return episodes, obj_keys or []


def load_h5_files(paths: str | Sequence[str], **kw) -> tuple[list[Episode], list[str]]:
    """`load_h5_episodes` over several files (e.g. a dataset plus its spec demos), concatenated in order.
    All files must use the same object slots."""
    paths = [paths] if isinstance(paths, str) else list(paths)
    episodes, names = [], None
    for path in paths:
        eps, n = load_h5_episodes(path, **kw)
        if names is not None and n != names:
            raise ValueError(f"{path}: object slots {n} differ from {names}")
        episodes, names = episodes + eps, n
    return episodes, names or []


# ------------------------------------------------------------------------------------------------
# Samples
# ------------------------------------------------------------------------------------------------

@dataclass
class Sample:
    exec_ep: int                 # episode providing the state
    call: int                    # index (in exec_ep.events) of the program call this step belongs to
    spec_ep: int                 # episode providing the demonstration
    program: int
    window: tuple[int, int]      # current program's spec window (subsampled indices, inclusive)
    state_t: int                 # raw timestep of the state in exec_ep
    target_prog: int
    eop: float
    scope: tuple[int, int] | None    # child's window relative to `window`; None for APIs
    args: dict[str, tuple[Any, bool]]
    context: np.ndarray


def pair_spec_episodes(episodes: Sequence[Episode], pair: str = "self", seed: int = 0,
                       match_structure: bool = True) -> list[int]:
    """For each episode, the index of the episode used as its task-spec demo.

    "self": its own demo. "task" (the paper's setting): another demo of the same task instance (same task id,
    same objects and goals: `Episode.instance`), i.e. the same task in a different layout, drawn at random;
    itself only if there is no other. Training also requires the same call structure (`match_structure`) so
    the scope labels line up; rollouts don't need labels and pass False."""
    if pair == "self":
        return list(range(len(episodes)))
    if pair != "task":
        raise ValueError(f"unknown pairing {pair!r}")
    rng = np.random.default_rng(seed)
    def key(ep):
        return (ep.task_id, ep.instance()) + ((ep.signature(),) if match_structure else ())
    groups: dict[tuple, list[int]] = {}
    for i, ep in enumerate(episodes):
        groups.setdefault(key(ep), []).append(i)
    out = []
    for i, ep in enumerate(episodes):
        others = [j for j in groups[key(ep)] if j != i]
        out.append(int(rng.choice(others)) if others else i)
    return out


def build_samples(episodes: Sequence[Episode], programs: ProgramSet, spec_stride: int = 1,
                  pair: str = "self", memory_factory: Callable[[], Memory] = NullMemory,
                  seed: int = 0,
                  memory_for_episode: Callable[[Episode, int], Memory] | None = None) -> list[Sample]:
    """`memory_for_episode(ep, ei)` overrides `memory_factory` when the memory needs to know which
    episode it is replaying (e.g. a cached-delta lookup keyed by episode, todo 5)."""
    spec_of = pair_spec_episodes(episodes, pair, seed)
    samples: list[Sample] = []
    for ei, ep in enumerate(episodes):
        spec_ep = episodes[spec_of[ei]]
        idx = subsample_index(len(spec_ep.frames), spec_stride)
        ep_samples: list[Sample] = []
        for k, e in enumerate(ep.events):
            if programs.is_primitive(e.name):
                continue
            se = spec_ep.events[k]          # same call in the spec demo (signatures match)
            win = (0, len(idx) - 1) if k == ep.root else to_spec_window(idx, se.start, se.end)
            for j, c in enumerate(e.children):
                child = ep.events[c]
                prim = programs.is_primitive(child.name)
                scope = None
                if not prim:
                    a, b = to_spec_window(idx, spec_ep.events[c].start, spec_ep.events[c].end)
                    a, b = min(max(a, win[0]), win[1]), min(max(b, win[0]), win[1])
                    scope = (a - win[0], b - win[0])
                ep_samples.append(Sample(
                    exec_ep=ei, call=k, spec_ep=spec_of[ei], program=programs.id(e.name), window=win,
                    state_t=child.start, target_prog=programs.id(child.name),
                    eop=float(j == len(e.children) - 1), scope=scope,
                    args=programs.encode_args(child.name, child.args) if prim else
                    programs.encode_args(child.name, {}),
                    context=np.zeros(0, np.float32)))
        _replay_memory(ep, programs, ep_samples,
                       memory_for_episode(ep, ei) if memory_for_episode else memory_factory())
        samples.extend(ep_samples)
    return samples


def _replay_memory(ep: Episode, programs: ProgramSet, samples: list[Sample], memory: Memory):
    """Fill each sample's `context` with the memory state at its timestep.

    Drives the memory exactly like the online executor: one `step()` per logged control
    step (state, and image frame if the trace has one), one `update_call()` per program call
    when it returns — end-step order, children before their parent — and `read()` at every
    decision point. A sample at time t therefore sees every call with end <= t, and nothing
    that happened after it. Samples sharing a timestep share one snapshot.
    """
    states, frames = ep.states, ep.memory_frames
    memory.reset(states[0] if states is not None else None,
                 frames[0] if frames is not None else None)
    order = sorted(range(len(ep.events)), key=lambda i: (ep.events[i].end, -i))  # children first
    ptr, last = 0, 0                                   # reset() covered step 0
    by_t: dict[int, list[int]] = {}
    for i, s in enumerate(samples):
        by_t.setdefault(s.state_t, []).append(i)
    for t in sorted(by_t):
        for u in range(last + 1, t + 1):               # step through every logged step...
            memory.step(states[u] if states is not None else None,
                        frames[u] if frames is not None else None)
            while ptr < len(order) and ep.events[order[ptr]].end <= u:   # ...draining calls
                e = ep.events[order[ptr]]
                memory.update_call(e.name, e.args, ok=e.ok,
                                    is_primitive=programs.is_primitive(e.name))
                ptr += 1
        while ptr < len(order) and ep.events[order[ptr]].end <= 0:        # degenerate empty calls
            e = ep.events[order[ptr]]
            memory.update_call(e.name, e.args, ok=e.ok,
                                is_primitive=programs.is_primitive(e.name))
            ptr += 1
        snap = memory.read().astype(np.float32)
        for i in by_t[t]:
            samples[i].context = snap
        last = t


def _args_key(s: Sample) -> tuple:
    return tuple(sorted((k, np.asarray(v).tobytes(), bool(m)) for k, (v, m) in s.args.items()))


def find_reactive_ambiguities(episodes: Sequence[Episode], samples: Sequence[Sample],
                              atol: float = 1e-3) -> list[tuple[Sample, Sample]]:
    """Consecutive steps of the same call whose inputs are identical but whose targets (program, EOP or API
    arguments) differ.

    NTP's core is reactive: (program, spec window, state) fully determines its output. If an expert
    makes a call that leaves the state unchanged (e.g. `release` with the gripper already open) and
    then does something else, the next step sees the same input and must output something different,
    which is impossible without memory, and the rollout loops. Fix the expert, or add memory.
    """
    out = []
    by_call: dict[tuple[int, int], list[Sample]] = {}
    for s in samples:
        by_call.setdefault((s.exec_ep, s.call), []).append(s)
    for steps in by_call.values():
        steps.sort(key=lambda s: s.state_t)
        frames = episodes[steps[0].exec_ep].frames
        for a, b in zip(steps, steps[1:]):
            same_in = np.allclose(frames[a.state_t], frames[b.state_t], atol=atol)
            if same_in and (a.target_prog, a.eop, _args_key(a)) != (b.target_prog, b.eop, _args_key(b)):
                out.append((a, b))
    return out


# ------------------------------------------------------------------------------------------------
# Torch dataset
# ------------------------------------------------------------------------------------------------

class NTPDataset(Dataset):
    def __init__(self, episodes: Sequence[Episode], samples: Sequence[Sample], programs: ProgramSet,
                 spec_stride: int = 1):
        self.samples = list(samples)
        self.heads = programs.arg_heads()
        self.frames = [torch.from_numpy(np.asarray(ep.frames, np.float32)) for ep in episodes]
        self.spec_frames = [f[torch.from_numpy(subsample_index(len(f), spec_stride))] for f in self.frames]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        a, b = s.window
        spec = self.spec_frames[s.spec_ep][a:b + 1]
        item = {
            "program": s.program,
            "spec": spec,
            "state": self.frames[s.exec_ep][s.state_t],
            "target_prog": s.target_prog,
            "eop": s.eop,
            "scope": scope_labels(len(spec), *s.scope) if s.scope else None,
            "context": torch.from_numpy(s.context),
        }
        for name, (v, present) in s.args.items():
            item[f"arg/{name}"] = torch.as_tensor(v)
            item[f"argmask/{name}"] = present
        return item


def collate(items: list[dict]) -> dict[str, torch.Tensor]:
    B, T = len(items), max(len(it["spec"]) for it in items)
    F = items[0]["spec"].shape[-1]
    spec = torch.zeros(B, T, F)
    mask = torch.zeros(B, T, dtype=torch.bool)
    scope = torch.full((B, T), -100, dtype=torch.long)          # -100 = ignored by cross_entropy
    for i, it in enumerate(items):
        n = len(it["spec"])
        spec[i, :n], mask[i, :n] = it["spec"], True
        if it["scope"] is not None:
            scope[i, :n] = it["scope"]
    out = {
        "program": torch.tensor([it["program"] for it in items]),
        "spec": spec, "spec_mask": mask,
        "state": torch.stack([it["state"] for it in items]),
        "target_prog": torch.tensor([it["target_prog"] for it in items]),
        "eop": torch.tensor([it["eop"] for it in items], dtype=torch.float32),
        "scope": scope,
        "context": torch.stack([it["context"] for it in items]),
    }
    for k in items[0]:
        if k.startswith("arg/"):
            out[k] = torch.stack([it[k] for it in items])
        elif k.startswith("argmask/"):
            out[k] = torch.tensor([it[k] for it in items])
    return out
