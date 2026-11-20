"""Program registry: which programs exist, which ones are robot APIs, and what arguments the APIs take.

NTP never sees program *names*, only integer ids. This module is the single place that maps
between the two and between raw API argument dicts (as logged in the trace) and the tensors that
the API argument heads are trained on.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class ArgSpec:
    """One argument of a robot API.

    kind="cat":  categorical, value must be one of `choices` (e.g. an object name, a move mode).
    kind="cont": continuous vector of length `dim` (e.g. a raw xyz target), trained with MSE.
    """
    name: str
    kind: str
    choices: tuple[str, ...] = ()
    dim: int = 0

    def __post_init__(self):
        if self.kind == "cat" and not self.choices:
            raise ValueError(f"categorical arg {self.name!r} needs choices")
        if self.kind == "cont" and self.dim <= 0:
            raise ValueError(f"continuous arg {self.name!r} needs dim > 0")
        if self.kind not in ("cat", "cont"):
            raise ValueError(f"unknown arg kind {self.kind!r}")

    @property
    def out_dim(self) -> int:
        return len(self.choices) if self.kind == "cat" else self.dim


@dataclass(frozen=True)
class ProgramSpec:
    name: str
    primitive: bool
    args: tuple[ArgSpec, ...] = ()


@dataclass
class ProgramSet:
    """Ordered collection of programs. Program id == index in `programs`."""
    programs: list[ProgramSpec]
    root: str
    _index: dict[str, int] = field(init=False, repr=False)

    def __post_init__(self):
        self._index = {p.name: i for i, p in enumerate(self.programs)}
        if len(self._index) != len(self.programs):
            raise ValueError("duplicate program names")
        if self.root not in self._index:
            raise ValueError(f"root program {self.root!r} not in program set")
        if self[self.root].primitive:
            raise ValueError("root program cannot be primitive")

    # lookup ---------------------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.programs)

    def __getitem__(self, key: int | str) -> ProgramSpec:
        return self.programs[self._index[key] if isinstance(key, str) else key]

    def id(self, name: str) -> int:
        return self._index[name]

    def name(self, pid: int) -> str:
        return self.programs[pid].name

    def is_primitive(self, key: int | str) -> bool:
        return self[key].primitive

    @property
    def root_id(self) -> int:
        return self._index[self.root]

    @property
    def primitive_mask(self) -> np.ndarray:
        return np.array([p.primitive for p in self.programs], dtype=bool)

    def arg_heads(self) -> dict[str, ArgSpec]:
        """All distinct argument heads across APIs, keyed by arg name.

        Heads are shared by name: `move_to.obj` and a hypothetical `push.obj` use the same head.
        Two APIs that use the same arg name must agree on its spec.
        """
        heads: dict[str, ArgSpec] = {}
        for p in self.programs:
            for a in p.args:
                if a.name in heads and heads[a.name] != a:
                    raise ValueError(f"conflicting specs for arg {a.name!r}")
                heads[a.name] = a
        return heads

    # persistence ------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {"root": self.root, "programs": [
            {"name": p.name, "primitive": p.primitive,
             "args": [{"name": a.name, "kind": a.kind, "choices": list(a.choices), "dim": a.dim}
                      for a in p.args]} for p in self.programs]}

    @classmethod
    def from_dict(cls, d: dict) -> "ProgramSet":
        return cls([ProgramSpec(p["name"], p["primitive"],
                                tuple(ArgSpec(a["name"], a["kind"], tuple(a["choices"]), a["dim"])
                                      for a in p["args"])) for p in d["programs"]], d["root"])

    # argument (de)serialisation -------------------------------------------------------------
    def encode_args(self, program: str, args: dict[str, Any]) -> dict[str, tuple[Any, bool]]:
        """Map a logged args dict to {head_name: (target, present)} for every head.

        Absent args (not used by this API, or not given in this call) get present=False and are
        masked out of the loss.
        """
        spec = {a.name: a for a in self[program].args}
        out: dict[str, tuple[Any, bool]] = {}
        for name, head in self.arg_heads().items():
            if name in spec and name in args and args[name] is not None:
                v = args[name]
                if head.kind == "cat":
                    out[name] = (head.choices.index(v), True)
                else:
                    out[name] = (np.asarray(v, dtype=np.float32).reshape(head.dim), True)
            else:
                out[name] = ((0 if head.kind == "cat" else np.zeros(head.dim, np.float32)), False)
        return out

    def decode_args(self, program: int | str, head_outputs: dict[str, Any]) -> dict[str, Any]:
        """Turn per-head network outputs (argmax index / vector) into an API args dict."""
        args = {}
        for a in self[program].args:
            v = head_outputs[a.name]
            args[a.name] = a.choices[int(v)] if a.kind == "cat" else np.asarray(v).tolist()
        return args


# ------------------------------------------------------------------------------------------------
# Default program sets
# ------------------------------------------------------------------------------------------------

MOVE_MODES = ("above", "at", "stack", "safe")


def block_stacking_programs(object_names: Sequence[str], modes: Sequence[str] = MOVE_MODES,
                            with_raw_target: bool = False) -> ProgramSet:
    """Program hierarchy used by the NTP paper and by datasets/collect.py:

        block_stacking -> pick_and_place -> {pick, place} -> {move_to, grip, release}

    `with_raw_target` adds a continuous xyz argument to move_to (used by counting tasks that
    move to a raw position instead of an object).
    """
    move_args = [ArgSpec("obj", "cat", tuple(object_names)), ArgSpec("mode", "cat", tuple(modes))]
    if with_raw_target:
        move_args.append(ArgSpec("target", "cont", dim=3))
    return ProgramSet(
        programs=[
            ProgramSpec("block_stacking", primitive=False),
            ProgramSpec("pick_and_place", primitive=False),
            ProgramSpec("pick", primitive=False),
            ProgramSpec("place", primitive=False),
            ProgramSpec("move_to", primitive=True, args=tuple(move_args)),
            ProgramSpec("grip", primitive=True),
            ProgramSpec("release", primitive=True),
        ],
        root="block_stacking",
    )


API_NAMES = ("move_to", "grip", "release", "home")   # robot APIs used by datasets/collect*.py


def programs_from_episodes(episodes: Sequence[Any], object_names: Sequence[str],
                           apis: Sequence[str] = API_NAMES) -> ProgramSet:
    """Program set covering every call in `episodes` (objects with `.events` of `.name`/`.args`, e.g.
    ntp.data.Episode), for tasks beyond block stacking (sorting, clean-up, the counting tasks).

    Programs and modes that block_stacking_programs knows keep its order (so stacking data gets the same
    ids); anything else is appended in first-seen order. `move_to` takes `obj` (one of `object_names`) and
    `mode`; the other APIs take no arguments.
    """
    base = [p.name for p in block_stacking_programs(object_names).programs]
    seen, modes, roots = [], [], set()
    for ep in episodes:
        for e in ep.events:
            if e.name not in seen:
                seen.append(e.name)
            if e.name == "move_to" and e.args.get("mode") is not None and e.args["mode"] not in modes:
                modes.append(e.args["mode"])
            if e.parent < 0:
                roots.add(e.name)
    if len(roots) != 1:
        raise ValueError(f"episodes must share one root program, found {sorted(roots)}")
    names = [n for n in base if n in seen] + [n for n in seen if n not in base]
    modes = [m for m in MOVE_MODES if m in modes] + [m for m in modes if m not in MOVE_MODES]
    move_args = (ArgSpec("obj", "cat", tuple(object_names)), ArgSpec("mode", "cat", tuple(modes)))
    return ProgramSet([ProgramSpec(n, n in apis, move_args if n == "move_to" else ()) for n in names],
                      root=roots.pop())
