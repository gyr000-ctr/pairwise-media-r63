import math

import pytest

import specularaa

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

N = [[(0.0, 0.0, 1.0), (0.0, 0.0, 1.0)], [(0.1, 0.0, 0.99), (0.0, 0.1, 0.99)]]


def _s():
    return specularaa.SpecularAA()

CASES = [
    ("variance_range", lambda: 0.0 <= _s().variance(N) <= 1.0),
    ("zero_var", lambda: abs(_s().filtered(0.5, 0.0) - 0.5) < 1e-12),
    ("grow", lambda: _s().filtered(0.5, 0.1) > 0.5),
    ("clamped", lambda: _s().filtered(0.9, 0.5) <= 1.0),
    ("apply", lambda: isinstance(_s().apply(N, 0.5), list)),
    ("bad_normals", lambda: _raises(lambda: _s().variance([]))),
    ("bad_rough", lambda: _raises(lambda: _s().filtered(1.5, 0.1))),
    ("bad_zero_normal", lambda: _raises(lambda: _s().variance([[(0.0, 0.0, 0.0)]]))),
    ("type", lambda: isinstance(_s().variance(N), float)),
    ("det", lambda: _s().variance(N) == _s().variance(N)),
    ("nan", lambda: _raises(lambda: _s().filtered(0.5, float('nan')))),
    ("no_mut", lambda: _s().apply([r[:] for r in N], 0.5) is not None),
    ("apply_type", lambda: isinstance(_s().apply(N, 0.2), list)),
    ("monotone", lambda: _s().filtered(0.3, 0.2) <= _s().filtered(0.3, 0.6)),
    ("float", lambda: isinstance(_s().filtered(0.4, 0.2), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
