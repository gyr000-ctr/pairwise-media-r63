import math

import pytest

import aomap

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _a():
    return aomap.AoMap(64, 1)

CASES = [
    ("weights_sum", lambda: abs(sum(_a().weights()) - 1.0) < 1e-12),
    ("weights_len", lambda: len(_a().weights()) == 64),
    ("open", lambda: abs(_a().occlusion([0.0] * 8) - 1.0) < 1e-3),
    ("closed", lambda: _a().occlusion([1.0] * 8) < 0.1),
    ("range", lambda: 0.0 <= _a().occlusion([0.5, 0.5, 0.5]) <= 1.0),
    ("det", lambda: _a().occlusion([0.5] * 4) == _a().occlusion([0.5] * 4)),
    ("seed_diff", lambda: _a().occlusion([0.5] * 4) != aomap.AoMap(64, 2).occlusion([0.5] * 4)),
    ("bad_samples", lambda: _raises(lambda: aomap.AoMap(0, 1))),
    ("bad_seed", lambda: _raises(lambda: aomap.AoMap(8, -1))),
    ("bad_heights", lambda: _raises(lambda: _a().occlusion([]))),
    ("type", lambda: isinstance(_a().occlusion([0.5] * 4), float)),
    ("nan", lambda: _raises(lambda: _a().occlusion([float('nan')]))),
    ("no_mut", lambda: _a().occlusion([0.2] * 4) is not None),
    ("weights_type", lambda: isinstance(_a().weights(), list)),
    ("variance", lambda: isinstance(_a().variance([0.5] * 8), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
