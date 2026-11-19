"""
ntp_stack_tasks.py: simulator-independent helpers for stack_2000.json.
"""
import json
import numpy as np

# Object slots in the raw trace, shared by every task (stacking has 8 cubes; counting tasks pad up to this).
N_SLOTS = 8


def slot_names(names, n_slots=N_SLOTS):
    """Slot labels for obj_pos columns: real object names first, then 'pad<i>' for empty slots."""
    if len(names) > n_slots:
        raise ValueError(f"{len(names)} objects do not fit in {n_slots} slots")
    return list(names) + [f"pad{i}" for i in range(len(names), n_slots)]


def pad_slots(obj_pos, n_slots=N_SLOTS):
    """obj_pos (T, N, 3) -> (obj_pos (T, n_slots, 3) float32, obj_valid (T, n_slots) bool).
    Padded slots are (0, 0, 0) with valid = False."""
    obj_pos = np.asarray(obj_pos, dtype=np.float32)
    T, N = obj_pos.shape[:2]
    if N > n_slots:
        raise ValueError(f"{N} objects do not fit in {n_slots} slots")
    out = np.zeros((T, n_slots, 3), np.float32)
    out[:, :N] = obj_pos
    valid = np.zeros((T, n_slots), bool)
    valid[:, :N] = True
    return out, valid


def load_task_file(path):
    with open(path) as f:
        return json.load(f)


def make_split(spec, n_train=1000, seed=0):
    """Seeded train/test split of task ids. The json has no split field."""
    ids = [t["id"] for t in spec["tasks"]]
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(ids))
    train = sorted(ids[i] for i in perm[:n_train])
    test = sorted(ids[i] for i in perm[n_train:])
    return {"seed": seed, "train": train, "test": test}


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
    """[(top, bottom), ...], reordered if needed so every goal is executable (see order_goals)."""
    return order_goals([(g["src"], g["target"]) for g in task["goals"]])


def is_on_top(p_src, p_tgt, cube=0.05, xy_tol=0.03, dz_tol=0.01):
    """src is resting on tgt: horizontally aligned, ~one cube height above."""
    d = np.asarray(p_src, float) - np.asarray(p_tgt, float)
    return bool(np.linalg.norm(d[:2]) < xy_tol and abs(d[2] - cube) < dz_tol)


def check_constraints(positions, constraints, **kw):
    """positions: {name: xyz}. constraints: the task's end_constraints list."""
    for c in constraints:
        assert c["type"] == "on_top", c
        if not is_on_top(positions[c["src"]], positions[c["target"]], **kw):
            return False
    return True


def sample_layout(names, xlim, ylim, min_sep=0.10, margin=0.03, rng=np.random, tries=2000):
    """Rejection-sample non-overlapping xy positions for every cube. Returns {name: xy}."""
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
