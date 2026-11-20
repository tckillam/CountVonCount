"""
ntp_tasks.py: simulator-independent task definitions for the three NTP tasks (Xu et al., ICRA 2018).

  stacking  block_stacking -> pick_and_place -> pick / place        8 cubes, goal towers from stack_2000.json
  sorting   object_sorting -> pick_and_drop  -> pick / drop         4 categories -> 4 trays; a task is a
            category->tray mapping (4^4 = 256). Train on the 4 cyclic mappings that cover every
            category-tray pair, test on the other 252 (paper Sec. VI). 1-3 objects per category per episode.
  cleanup   table_cleanup  -> pick_and_place (bowls, into the bin then onto each other, in the task's order)
                           -> pick_and_drop  (forks, dropped onto the top bowl)
            1-4 bowls x every stacking order x 0-8 forks = 297 tasks (paper Sec. VIII, scaled down).

Leaf APIs everywhere: move_to(obj, mode), grip, release.

Every task kind has a FIXED slot layout (graspable objects first, containers last), padded to N_SLOTS in the
raw trace. Slots for objects absent from an episode report (0, 0, 0) with obj_valid = False.
Geometry here is the source of truth for both the simulator and the success checks.
"""
import itertools
import json
import os
import re

import numpy as np

# Object slots in the raw trace, shared by every task.
N_SLOTS = 16
TASK_KINDS = ("stacking", "sorting", "cleanup")
ROOT_PROGRAM = {"stacking": "block_stacking", "sorting": "object_sorting", "cleanup": "table_cleanup"}

SORT_CATEGORIES = ("red_cube", "blue_block", "green_bar", "yellow_slab")
N_TRAYS = 4
MAX_PER_CATEGORY = 3
MAX_BOWLS, MAX_FORKS = 4, 8

# Geometry (metres). box size = half extents; cylinder size = (radius, half-height);
# bin size = FULL outer extents (x, y, z) with wall thickness `wall`. rgba None = per-index palette.
# The open Sawyer gripper leaves a ~7.7 cm inner gap (closing along y) and its fingertips reach 1.4 cm below the
# eef point. All graspable objects are boxes: MuJoCo's flat contacts on short cylinders are unstable (a cylinder
# stack jitters and walks over by itself, and round objects get tipped by a passing finger), while boxes are stable.
# The 4 sorting categories differ in colour AND proportions (cube, tall block, wide bar, flat slab).
OBJECT_TYPES = {
    "cube": dict(shape="box", size=(0.025, 0.025, 0.025), rgba=None),
    "red_cube": dict(shape="box", size=(0.02, 0.02, 0.02), rgba=(0.85, 0.1, 0.1, 1)),
    "blue_block": dict(shape="box", size=(0.015, 0.015, 0.024), rgba=(0.1, 0.3, 0.9, 1)),
    "green_bar": dict(shape="box", size=(0.015, 0.025, 0.025), rgba=(0.1, 0.7, 0.2, 1)),
    "yellow_slab": dict(shape="box", size=(0.02, 0.02, 0.012), rgba=(0.95, 0.85, 0.1, 1)),
    # Bowls are short square blocks (see above) so they stack stably.
    "bowl": dict(shape="box", size=(0.02, 0.02, 0.014), rgba=(0.95, 0.95, 0.95, 1), density=1500),
    "fork": dict(shape="box", size=(0.022, 0.008, 0.009), rgba=(0.8, 0.1, 0.1, 1)),
    "tray": dict(shape="bin", size=(0.15, 0.15, 0.04), wall=0.01, rgba=(0.3, 0.3, 0.35, 1)),
    # Deep bin: forks sliding off a 4-bowl stack (~12 cm tall) bounce over lower walls. The gripper body
    # (~6 x 10 cm) still fits inside, so the first bowl can be lowered to the floor.
    "bin": dict(shape="bin", size=(0.17, 0.17, 0.12), wall=0.01, rgba=(0.45, 0.3, 0.15, 1)),
}
# Fixed container positions (table frame, xy) and the region graspable objects are scattered in.
CONTAINER_XY = {"tray_0": (0.2, -0.27), "tray_1": (0.2, -0.09), "tray_2": (0.2, 0.09), "tray_3": (0.2, 0.27),
                "bin": (0.2, 0.0)}
OBJECT_REGION = {"sorting": dict(xlim=(-0.27, 0.10), ylim=(-0.30, 0.30)),
                 "cleanup": dict(xlim=(-0.27, 0.10), ylim=(-0.30, 0.30))}   # stacking: from the task file
DEFAULTS = {  # collector defaults per kind
    "stacking": dict(split_file="stack_split.json", n_train=1000, demos_per_task=1),
    "sorting": dict(split_file="sort_split.json", n_train=None, demos_per_task=125),   # 4 x 125 = 500 (paper)
    "cleanup": dict(split_file="cleanup_split.json", n_train=240, demos_per_task=4),
}
STACK_TASK_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stack_2000.json")


# ---------------------------------------------------------------------------------------------------------------
# Slots and geometry
# ---------------------------------------------------------------------------------------------------------------

def kind_slots(kind):
    """Fixed (unpadded) slot names for a task kind."""
    if kind == "stacking":
        return [f"cube_{i}" for i in range(8)]
    if kind == "sorting":
        return [f"{c}_{i}" for c in SORT_CATEGORIES for i in range(MAX_PER_CATEGORY)] + \
               [f"tray_{t}" for t in range(N_TRAYS)]
    if kind == "cleanup":
        return [f"bowl_{i}" for i in range(MAX_BOWLS)] + [f"fork_{i}" for i in range(MAX_FORKS)] + ["bin"]
    raise ValueError(f"unknown task kind {kind!r}; expected one of {TASK_KINDS}")


def obj_type(name):
    """'blue_block_2' -> 'blue_block', 'bin' -> 'bin'."""
    return re.sub(r"_\d+$", "", name)


def is_container(name):
    return OBJECT_TYPES[obj_type(name)]["shape"] == "bin"


def half_height(name):
    t = OBJECT_TYPES[obj_type(name)]
    return {"box": lambda s: s[2], "cylinder": lambda s: s[1], "bin": lambda s: s[2] / 2}[t["shape"]](t["size"])


def container_levels(name):
    """(floor top, rim) heights relative to the container's body origin (its centre)."""
    t = OBJECT_TYPES[obj_type(name)]
    h = t["size"][2]
    return -h / 2 + t["wall"], h / 2


def inner_half(name):
    t = OBJECT_TYPES[obj_type(name)]
    return (t["size"][0] - 2 * t["wall"]) / 2, (t["size"][1] - 2 * t["wall"]) / 2


def slot_names(names, n_slots=N_SLOTS):
    """Slot labels for obj_pos columns: real slot names first, then 'pad<i>' for empty slots."""
    if len(names) > n_slots:
        raise ValueError(f"{len(names)} objects do not fit in {n_slots} slots")
    return list(names) + [f"pad{i}" for i in range(len(names), n_slots)]


def pad_slots(obj_pos, n_slots=N_SLOTS, valid=None):
    """obj_pos (T, N, 3) -> (obj_pos (T, n_slots, 3) float32, obj_valid (T, n_slots) bool).
    `valid` (N,) marks which of the N real slots hold an object this episode (default: all).
    Padded and absent slots are (0, 0, 0) with valid = False."""
    obj_pos = np.asarray(obj_pos, dtype=np.float32)
    T, N = obj_pos.shape[:2]
    if N > n_slots:
        raise ValueError(f"{N} objects do not fit in {n_slots} slots")
    v = np.ones(N, bool) if valid is None else np.asarray(valid, bool)
    out = np.zeros((T, n_slots, 3), np.float32)
    out[:, :N] = obj_pos * v[None, :, None]
    mask = np.zeros((T, n_slots), bool)
    mask[:, :N] = v
    return out, mask


# ---------------------------------------------------------------------------------------------------------------
# Task spaces and splits
# ---------------------------------------------------------------------------------------------------------------

def load_task_file(path):
    with open(path) as f:
        return json.load(f)


def sorting_tasks():
    """All 256 category -> tray mappings (several categories may share a tray)."""
    return [dict(id=f"sort_{k:03d}", name="sorting",
                 mapping={c: f"tray_{t}" for c, t in zip(SORT_CATEGORIES, trays)})
            for k, trays in enumerate(itertools.product(range(N_TRAYS), repeat=len(SORT_CATEGORIES)))]


def cleanup_tasks():
    """Bowl count 1-4 x every stacking order of those bowls x fork count 0-8."""
    tasks = []
    for nb in range(1, MAX_BOWLS + 1):
        for order in itertools.permutations(range(nb)):
            for nf in range(MAX_FORKS + 1):
                tasks.append(dict(id=f"cleanup_{len(tasks):03d}", name="cleanup",
                                  bowl_order=[f"bowl_{i}" for i in order], n_forks=nf))
    return tasks


def load_tasks(kind, task_file=None):
    """{'name', 'tasks': [...]} for a kind. Stacking reads stack_2000.json; the others are generated."""
    if kind == "stacking":
        return load_task_file(task_file or STACK_TASK_FILE)
    if kind == "sorting":
        return dict(name=kind, tasks=sorting_tasks())
    if kind == "cleanup":
        return dict(name=kind, tasks=cleanup_tasks())
    raise ValueError(f"unknown task kind {kind!r}")


def make_split(spec, n_train=1000, seed=0):
    """Seeded train/test split of task ids."""
    ids = [t["id"] for t in spec["tasks"]]
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(ids))
    train = sorted(ids[i] for i in perm[:n_train])
    test = sorted(ids[i] for i in perm[n_train:])
    return {"seed": seed, "train": train, "test": test}


def sorting_split(spec):
    """Paper split: train on the 4 cyclic mappings (category c -> tray (c + s) % 4), which together cover
    all 16 category-tray pairs; test on the remaining 252."""
    cyc = [{c: f"tray_{(i + s) % N_TRAYS}" for i, c in enumerate(SORT_CATEGORIES)} for s in range(N_TRAYS)]
    train = sorted(t["id"] for t in spec["tasks"] if t["mapping"] in cyc)
    return {"seed": None, "train": train, "test": sorted(t["id"] for t in spec["tasks"] if t["id"] not in train)}


def default_split(kind, spec, n_train=None, seed=0):
    if kind == "sorting":
        return sorting_split(spec)
    return make_split(spec, n_train=n_train or DEFAULTS[kind]["n_train"], seed=seed)


# ---------------------------------------------------------------------------------------------------------------
# Episodes: which objects are present, the expert's goal sequence, and the success constraints
# ---------------------------------------------------------------------------------------------------------------

def sample_present(kind, task, rng=np.random):
    """Slot names present this episode (uses the global np.random by default, so seed it first)."""
    if kind == "stacking":
        return kind_slots(kind)
    if kind == "sorting":
        counts = rng.randint(1, MAX_PER_CATEGORY + 1, size=len(SORT_CATEGORIES))
        return [f"{c}_{i}" for c, n in zip(SORT_CATEGORIES, counts) for i in range(n)] + \
               [f"tray_{t}" for t in range(N_TRAYS)]
    if kind == "cleanup":
        return sorted(task["bowl_order"]) + [f"fork_{i}" for i in range(task["n_forks"])] + ["bin"]
    raise ValueError(f"unknown task kind {kind!r}")


def order_goals(goals):
    """Stable topological sort of [(top, bottom), ...] so the expert never has to pick a cube
    that already has something on it, and never stacks onto a cube that still has to move.
    (top, bottom) is ready when: nothing has been placed on `top` yet, and `bottom` is not itself
    waiting to be moved. A file that is already bottom-up comes back unchanged."""
    pending, out, covered = list(goals), [], set()
    while pending:
        pending_src = {t for t, _ in pending}
        for g in pending:
            top, bottom = g
            if top not in covered and (bottom not in pending_src or bottom == top):
                break
        else:                       # cycle / malformed: fall back to the given order
            g = pending[0]
        pending.remove(g)
        out.append(g)
        covered.add(g[1])
    return out


def task_to_expert_spec(task):
    """Stacking: [(top, bottom), ...], reordered if needed so every goal is executable (see order_goals)."""
    return order_goals([(g["src"], g["target"]) for g in task["goals"]])


def episode_goals(kind, task, present, rng=np.random):
    """Expert goal sequence [(program, src, dest), ...] and success constraints [{type, src, target}, ...].
    Sorting shuffles the object order (global np.random by default), so the demo order varies per episode."""
    if kind == "stacking":
        goals = [("pick_and_place", t, b) for t, b in task_to_expert_spec(task)]
        return goals, [dict(c) for c in task["end_constraints"]]
    if kind == "sorting":
        objs = [n for n in present if not is_container(n)]
        objs = [objs[i] for i in rng.permutation(len(objs))]
        goals = [("pick_and_drop", o, task["mapping"][obj_type(o)]) for o in objs]
        return goals, [dict(type="in", src=o, target=d) for _, o, d in goals]
    if kind == "cleanup":
        order = list(task["bowl_order"])
        goals = [("pick_and_place", order[0], "bin")] + \
                [("pick_and_place", b, below) for below, b in zip(order, order[1:])]
        cons = [dict(type="in", src=order[0], target="bin")] + \
               [dict(type="on_top", src=b, target=below) for below, b in zip(order, order[1:])]
        forks = [n for n in present if obj_type(n) == "fork"]
        goals += [("pick_and_drop", f, order[-1]) for f in forks]
        cons += [dict(type="in", src=f, target="bin") for f in forks]
        return goals, cons
    raise ValueError(f"unknown task kind {kind!r}")


# ---------------------------------------------------------------------------------------------------------------
# Success checks
# ---------------------------------------------------------------------------------------------------------------

def is_on_top(p_src, p_tgt, dz=0.05, xy_tol=0.03, dz_tol=0.01):
    """src is resting on tgt: horizontally aligned, centres `dz` apart vertically."""
    d = np.asarray(p_src, float) - np.asarray(p_tgt, float)
    return bool(np.linalg.norm(d[:2]) < xy_tol and abs(d[2] - dz) < dz_tol)


def is_inside(p_src, p_cont, container, max_rise=0.3):
    """src's centre is within the container's inner footprint and above its floor (may stick out the top,
    e.g. a fork lying on a bowl stack)."""
    d = np.asarray(p_src, float) - np.asarray(p_cont, float)
    hx, hy = inner_half(container)
    floor, _ = container_levels(container)
    return bool(abs(d[0]) <= hx and abs(d[1]) <= hy and floor <= d[2] <= floor + max_rise)


def constraint_ok(c, positions):
    s, t = positions[c["src"]], positions[c["target"]]
    if c["type"] == "on_top":
        return is_on_top(s, t, dz=half_height(c["src"]) + half_height(c["target"]))
    if c["type"] == "in":
        return is_inside(s, t, c["target"])
    raise ValueError(f"unknown constraint type {c['type']!r}")


def check_constraints(positions, constraints):
    """positions: {name: xyz}. constraints: [{type, src, target}, ...]."""
    return all(constraint_ok(c, positions) for c in constraints)


def sample_layout(names, xlim, ylim, min_sep=0.10, margin=0.03, rng=np.random, tries=2000):
    """Rejection-sample non-overlapping xy positions for every object. Returns {name: xy}."""
    lo = np.array([xlim[0] + margin, ylim[0] + margin])
    hi = np.array([xlim[1] - margin, ylim[1] - margin])
    pos = {}
    for n in names:
        for _ in range(tries):
            xy = rng.uniform(lo, hi)
            if all(np.linalg.norm(xy - q) >= min_sep for q in pos.values()):
                pos[n] = xy
                break
        else:
            raise RuntimeError(f"could not place {n}; reduce min_sep or margin")
    return pos
