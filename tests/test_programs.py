import numpy as np
import pytest

from ntp.programs import ArgSpec, ProgramSet, ProgramSpec, block_stacking_programs


def test_block_stacking_hierarchy():
    P = block_stacking_programs(["a", "b"])
    assert P.root == "block_stacking" and P.root_id == 0
    assert [p.name for p in P.programs if p.primitive] == ["move_to", "grip", "release"]
    assert set(P.arg_heads()) == {"obj", "mode"}


def test_encode_decode_roundtrip():
    P = block_stacking_programs(["a", "b", "c"], with_raw_target=True)
    enc = P.encode_args("move_to", {"obj": "c", "mode": "stack"})
    assert enc["obj"] == (2, True) and enc["mode"][1] and not enc["target"][1]
    assert P.decode_args("move_to", {"obj": 2, "mode": P.arg_heads()["mode"].choices.index("stack"),
                                     "target": np.zeros(3)})["obj"] == "c"
    # grip takes no args: everything masked
    assert not any(present for _, present in P.encode_args("grip", {}).values())


def test_serialisation():
    P = block_stacking_programs(["a", "b"], with_raw_target=True)
    Q = ProgramSet.from_dict(P.to_dict())
    assert Q.programs == P.programs and Q.root == P.root


def test_validation():
    with pytest.raises(ValueError):
        ProgramSet([ProgramSpec("x", True)], root="x")          # primitive root
    with pytest.raises(ValueError):
        ProgramSet([ProgramSpec("r", False),
                    ProgramSpec("a", True, (ArgSpec("o", "cat", ("x",)),)),
                    ProgramSpec("b", True, (ArgSpec("o", "cat", ("y",)),))], root="r").arg_heads()


def test_programs_from_episodes():
    from types import SimpleNamespace as NS
    from ntp.programs import programs_from_episodes

    def ep(*calls):  # (name, parent, args)
        return NS(events=[NS(name=n, parent=p, args=a) for n, p, a in calls])

    names = ["cube_0", "cube_1"]
    stack = ep(("block_stacking", -1, {}), ("pick_and_place", 0, {}), ("pick", 1, {}),
               ("move_to", 2, {"obj": "cube_0", "mode": "safe"}), ("move_to", 2, {"obj": "cube_0", "mode": "at"}),
               ("grip", 2, {}), ("place", 1, {}), ("move_to", 6, {"obj": "cube_1", "mode": "stack"}),
               ("release", 6, {}), ("move_to", 6, {"obj": "cube_1", "mode": "above"}))
    P, ref = programs_from_episodes([stack], names), block_stacking_programs(names)
    assert P.programs == ref.programs and P.root == ref.root   # same ids as the hand-written set

    button = ep(("press_button", -1, {}), ("grip", 0, {}), ("move_to", 0, {"obj": "button", "mode": "above"}),
                ("press", 0, {}), ("move_to", 3, {"obj": "button", "mode": "press"}), ("home", 0, {}))
    P = programs_from_episodes([button], ["button", "clutter_d0"])
    assert P.root == "press_button" and P.is_primitive("home") and not P.is_primitive("press")
    assert P["move_to"].args[1].choices == ("above", "press")
    with pytest.raises(ValueError):
        programs_from_episodes([stack, button], names)   # mixed roots
