import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tests.toy_world import make_dataset  # noqa: E402
from ntp.programs import block_stacking_programs  # noqa: E402


@pytest.fixture(scope="session")
def toy():
    tasks, episodes, names = make_dataset(n_tasks=12, demos_per_task=2, seed=0)
    return tasks, episodes, names, block_stacking_programs(names)
