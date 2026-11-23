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


@dataclass
class Episode:
    frames: np.ndarray                      # (T, F) observation frames, one per logged step
    events: list[Event]                     # in call order; parent indices refer to this list
    task_id: str = ""
    memory_frames: np.ndarray | None = None  # (T, D) frames fed to Memory; defaults to `frames`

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

    @property
    def mem_frames(self) -> np.ndarray:
        return self.frames if self.memory_frames is None else self.memory_frames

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
    its place (its parent is still an old index). Parents of kept events must themselves be kept."""
    replace = replace or {}
    new = {old: k for k, old in enumerate(keep)}
    out = []
    for i in keep:
        e = replace.get(i, events[i])
        out.append(Event(e.name, e.args, new[e.parent] if e.parent >= 0 else -1, e.start, e.end))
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
    Only primitive runs are merged, so no merged event has children.
    """
    keep, replace = [], {}
    head = None              # index of the first move_to of the run that events[i - 1] belongs to
    for i, e in enumerate(events):
        # Primitives have no children, so consecutive sibling calls are adjacent in call order.
        if (e.name == "move_to" and head is not None and events[head].parent == e.parent
                and events[head].args.get("obj") == e.args.get("obj")):
            h = events[head]
            replace[head] = Event("move_to", dict(h.args, mode=e.args.get("mode")), h.parent, h.start, e.end)
            continue
        keep.append(i)
        head = i if e.name == "move_to" else None
    return _reindex(events, keep, replace)


def load_h5_episodes(path: str, frame_fn: Callable[..., np.ndarray] = object_state_frames,
                     success_only: bool = True, drop_noops: bool = True,
                     merge: bool | None = None) -> tuple[list[Episode], list[str]]:
    """Load episodes written by datasets/collect.py. Returns (episodes, object_names).

    drop_noops: remove zero-step primitive calls (see `drop_noop_calls`).
    merge: fold consecutive same-object moves (see `merge_moves`); None = on for the NTP task kinds
    (`MERGE_KINDS`, from the file / episode attr task_kind), off otherwise."""
    import h5py

    episodes, obj_keys = [], None
    with h5py.File(path, "r") as f:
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
            events = [Event(n, a, int(p), int(s), int(e)) for n, a, p, s, e in
                      zip(names, args, ev["parent"][()], ev["start"][()], ev["end"][()])]
            kind = str(f.attrs.get("task_kind") or g.attrs.get("task_kind") or g.attrs.get("task", ""))
            if merge if merge is not None else kind in MERGE_KINDS:
                events = merge_moves(events)
            if drop_noops:
                events = drop_noop_calls(events)
            obj_pos, eef_pos = g["obj_pos"][()], g["eef_pos"][()]
            # Absent / padded slots: `obj_valid` in raw traces (collect_ntp.py), all-zero positions in the
            # older format (collect_memory.py). Put them at the gripper so their relative offset is 0.
            valid = g["obj_valid"][()] if "obj_valid" in g else np.any(obj_pos != 0, axis=-1)
            obj_pos = np.where(valid[..., None], obj_pos, eef_pos[:, None, :])
            frames = frame_fn(obj_pos, eef_pos, g["grip"][()])
            episodes.append(Episode(frames, events, task_id=str(g.attrs.get("task_id", key))))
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
                  seed: int = 0) -> list[Sample]:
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
        _replay_memory(ep, programs, ep_samples, memory_factory())
        samples.extend(ep_samples)
    return samples


def _replay_memory(ep: Episode, programs: ProgramSet, samples: list[Sample], memory: Memory):
    """Fill each sample's `context` with the memory state at its timestep.

    Memory is updated after each API call; a sample at time t sees every call with end <= t.
    """
    mf = ep.mem_frames
    memory.reset(mf[0])
    apis = sorted((e for e in ep.events if programs.is_primitive(e.name)), key=lambda e: e.end)
    order = sorted(range(len(samples)), key=lambda i: samples[i].state_t)
    a, last = 0, 0
    for i in order:
        t = samples[i].state_t
        while a < len(apis) and apis[a].end <= t:
            e = apis[a]
            memory.update(mf[last + 1:e.end + 1] if e.end > last else mf[e.end:e.end + 1],
                          e.name, e.args)
            last, a = max(last, e.end), a + 1
        samples[i].context = memory.read().astype(np.float32)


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
