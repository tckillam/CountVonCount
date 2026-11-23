"""Which seed each collection attempt uses (collect_ntp.py / collect_memory.py, `--seed-scheme`).

counter (default, how every current dataset was made): one counter for the whole run, starting at --seed0 and
    advanced by every attempt of every task. A task's seeds therefore depend on how many attempts the tasks before
    it in the same process used, so splitting a run into pieces changes the episodes (see
    docs/dataset_generation.md). Kept as the default so the documented commands still reproduce the current files.
task_block: every task owns a block of BLOCK seeds, seed0 + task_index * BLOCK + attempt, where task_index is the
    task's position in a fixed list (the split file for NTP tasks, the job list for counting tasks). A task's
    episodes are then the same however the run is split or ordered.
"""
SCHEMES = ("counter", "task_block")
BLOCK = 1000          # seeds reserved per task (sorting, the worst case, needs ~180 attempts for 125 demos)


class SeedSchedule:
    """Seeds for successive attempts.

        s = SeedSchedule(scheme, seed0, limit)
        for each task:  s.start_task(task_index)
            while need more demos and s.has_next():  seed = s.next()
    """

    def __init__(self, scheme: str, seed0: int, limit: int | None = None, block: int = BLOCK):
        if scheme not in SCHEMES:
            raise ValueError(f"unknown seed scheme {scheme!r}, expected one of {SCHEMES}")
        self.scheme, self.seed0, self.block = scheme, seed0, block
        self.limit = limit                      # counter only: stop once the counter reaches this seed
        self.seed, self.attempt = seed0, 0

    def start_task(self, task_index: int, max_attempts: int | None = None):
        self.attempt = 0
        self.max_attempts = max_attempts
        if self.scheme == "task_block":
            if max_attempts is not None and max_attempts > self.block:
                raise ValueError(f"{max_attempts} attempts per task do not fit a block of {self.block} seeds")
            self.seed = self.seed0 + task_index * self.block

    def has_next(self) -> bool:
        if self.max_attempts is not None and self.attempt >= self.max_attempts:
            return False
        if self.scheme == "task_block":
            return self.attempt < self.block
        return self.limit is None or self.seed < self.limit

    def next(self) -> int:
        seed = self.seed
        self.seed += 1
        self.attempt += 1
        return seed
