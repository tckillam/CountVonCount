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
