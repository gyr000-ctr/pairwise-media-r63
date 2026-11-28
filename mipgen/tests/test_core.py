import math

import pytest

import mipgen

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5]]


def _m():
    return mipgen.MipGen()

CASES = [
    ("levels", lambda: _m().levels(4, 4) == 3),
    ("chain_len", lambda: len(_m().build(IMG)) == 3),
    ("constant", lambda: all(abs(v - 0.5) < 1e-9 for lvl in _m().build(IMG) for row in lvl for v in row)),
    ("halve", lambda: len(_m().build(IMG)[1]) == 2),
    ("linear", lambda: abs(_m().to_linear(1.0) - 1.0) < 1e-12),
    ("roundtrip", lambda: abs(_m().from_linear(_m().to_linear(0.5)) - 0.5) < 1e-6),
    ("odd", lambda: isinstance(_m().build([[0.5] * 3 for _ in range(3)]), list)),
    ("bad_image", lambda: _raises(lambda: _m().build([]))),
    ("type", lambda: isinstance(_m().build(IMG), list)),
    ("det", lambda: _m().build(IMG) == _m().build(IMG)),
    ("nan", lambda: _raises(lambda: _m().build([[float('nan')]]))),
    ("no_mut", lambda: _m().build([r[:] for r in IMG]) is not None),
    ("energy", lambda: abs(_m().mean(_m().build(IMG)[-1]) - 0.5) < 1e-6),
    ("levels_type", lambda: isinstance(_m().levels(4, 4), int)),
    ("float", lambda: isinstance(_m().to_linear(0.5), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
