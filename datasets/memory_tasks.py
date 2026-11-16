"""
memory_tasks.py: the three VLA-REPLICA memory/counting tasks, simulator-independent.

Variants are Table C.1 of VLA-REPLICA (Huang et al., 2026), IDs 51-80:
  pour_pepper  (Task 7): pour n shakes of pepper into the <color> plate, put the pepper to the
                         LEFT of the plate, return home
  lift_bowl    (Task 8): lift the <color> bowl n times, return home
  press_button (Task 9): press the button n times, return home

The paper's level ("Easy/Medium/Hard") counts distractor objects in the scene; which objects those
are is our choice: other-coloured plates/bowls (so colour matters) and generic clutter for the button.
"""
from dataclasses import dataclass, field, asdict

import numpy as np

TASKS = ("pour_pepper", "lift_bowl", "press_button")

COLORS = {
    "red": (0.85, 0.1, 0.1, 1), "green": (0.15, 0.7, 0.2, 1), "blue": (0.1, 0.3, 0.85, 1),
    "yellow": (0.95, 0.85, 0.1, 1), "orange": (0.95, 0.5, 0.1, 1), "purple": (0.6, 0.2, 0.8, 1),
}


@dataclass
class MemoryTask:
    task: str                        # one of TASKS
    n: int                           # required count (shakes / lifts / presses)
    color: str = ""                  # target plate / bowl colour ("" for the button)
    distractors: int = 0             # number of distractor objects
    split: str = "train"             # train / ID / OOD
    vid: int = -1                    # VLA-REPLICA variant id (51-80), -1 if sampled
    level: str = ""
    distractor_colors: list = field(default_factory=list)  # filled in when the scene is built

    @property
    def instruction(self):
        times = {1: "one time", 2: "two times", 3: "three times"}.get(self.n, f"{self.n} times")
        if self.task == "pour_pepper":
            s = "shake" if self.n == 1 else "shakes"
            return f"Pour {self.n} {s} of pepper into the {self.color} plate"
        if self.task == "lift_bowl":
            return f"Lift the {self.color} bowl {times}"
        return f"Press the button {times}"

    def to_dict(self):
        return asdict(self)


def _v(vid, task, level, n, color, split, d=0):
    return MemoryTask(task=task, n=n, color=color, distractors=d, split=split, vid=vid, level=level)


# Table C.1, IDs 51-80
VARIANTS = {v.vid: v for v in [
    _v(51, "pour_pepper", "Easy", 1, "red", "ID"),
    _v(52, "pour_pepper", "Easy", 3, "red", "ID"),
    _v(53, "pour_pepper", "Medium", 2, "red", "ID"),
    _v(54, "pour_pepper", "Medium", 1, "red", "ID", 1),
    _v(55, "pour_pepper", "Hard", 3, "red", "ID", 2),
    _v(56, "pour_pepper", "Easy", 4, "red", "OOD"),
    _v(57, "pour_pepper", "Easy", 5, "red", "OOD"),
    _v(58, "pour_pepper", "Medium", 1, "blue", "OOD"),
    _v(59, "pour_pepper", "Medium", 3, "blue", "OOD"),
    _v(60, "pour_pepper", "Hard", 5, "blue", "OOD"),
    _v(61, "lift_bowl", "Easy", 1, "green", "ID"),
    _v(62, "lift_bowl", "Easy", 1, "blue", "ID"),
    _v(63, "lift_bowl", "Medium", 3, "red", "ID"),
    _v(64, "lift_bowl", "Medium", 3, "green", "ID", 1),
    _v(65, "lift_bowl", "Hard", 3, "blue", "ID", 2),
    _v(66, "lift_bowl", "Easy", 2, "green", "OOD"),
    _v(67, "lift_bowl", "Easy", 2, "blue", "OOD"),
    _v(68, "lift_bowl", "Medium", 2, "red", "OOD"),
    _v(69, "lift_bowl", "Medium", 2, "yellow", "OOD"),
    _v(70, "lift_bowl", "Hard", 4, "yellow", "OOD"),
    _v(71, "press_button", "Easy", 1, "", "ID"),
    _v(72, "press_button", "Easy", 3, "", "ID"),
    _v(73, "press_button", "Medium", 1, "", "ID", 1),
    _v(74, "press_button", "Medium", 3, "", "ID", 1),
    _v(75, "press_button", "Hard", 3, "", "ID", 2),
    _v(76, "press_button", "Easy", 2, "", "OOD"),
    _v(77, "press_button", "Easy", 4, "", "OOD", 1),
    _v(78, "press_button", "Medium", 2, "", "OOD", 2),
    _v(79, "press_button", "Medium", 4, "", "OOD", 2),
    _v(80, "press_button", "Hard", 5, "", "OOD", 2),
]}

# Training distribution = the ID variants' counts / colours (paper Table 3, "Training & ID")
TRAIN_DIST = {
    "pour_pepper": dict(n=(1, 2, 3), colors=("red",)),
    "lift_bowl": dict(n=(1, 3), colors=("green", "red", "blue")),
    "press_button": dict(n=(1, 3), colors=("",)),
}
TARGET_KIND = {"pour_pepper": "plate", "lift_bowl": "bowl", "press_button": None}
DISTRACTOR_COLORS = {"plate": ("red", "blue", "yellow"), "bowl": ("green", "red", "blue", "yellow")}


def variants(task=None, split=None):
    return [v for v in VARIANTS.values()
            if (task is None or v.task == task) and (split is None or v.split == split)]


def parse_variant_ids(spec):
    """'51-55,60' -> [51, 52, 53, 54, 55, 60]"""
    out = []
    for part in str(spec).split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    for vid in out:
        if vid not in VARIANTS:
            raise ValueError(f"unknown variant {vid}; valid ids are 51-80")
    return out


def sample_training_task(task, rng, max_distractors=2):
    d = TRAIN_DIST[task]
    return MemoryTask(task=task, n=int(rng.choice(d["n"])), color=str(rng.choice(d["colors"])),
                      distractors=int(rng.integers(0, max_distractors + 1)), split="train")


class HysteresisCounter:
    """Counts low->high transitions of a scalar with hysteresis (so jitter can't double count).

    Counts an event when the value rises above `hi`; re-arms once it falls back below `lo`.
    """

    def __init__(self, lo, hi):
        assert lo < hi
        self.lo, self.hi = lo, hi
        self.reset()

    def reset(self):
        self.count, self.armed = 0, True

    def update(self, x, gate=True):
        if self.armed and gate and x > self.hi:
            self.count += 1
            self.armed = False
        elif not self.armed and x < self.lo:
            self.armed = True
        return self.count


def count_error(task, achieved):
    """Signed count error (positive = too many), for the proposal's over/under-count analysis."""
    return int(achieved) - int(task.n)
