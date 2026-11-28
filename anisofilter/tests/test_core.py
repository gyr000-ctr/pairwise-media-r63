import math

import pytest

import anisofilter

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _a():
    return anisofilter.AnisoFilter(16, 8)

CASES = [
    ("footprint", lambda: len(_a().footprint((0.1, 0.0), (0.0, 0.2))) == 2),
    ("ratio", lambda: _a().footprint((0.1, 0.0), (0.0, 0.2))[1] >= _a().footprint((0.1, 0.0), (0.0, 0.2))[0]),
    ("weights_sum", lambda: abs(sum(_a().weights(4.0)) - 1.0) < 1e-12),
    ("weights_len", lambda: len(_a().weights(4.0)) <= 8),
    ("iso", lambda: isinstance(_a().footprint((0.1, 0.0), (0.0, 0.1)), tuple)),
    ("bad_aniso", lambda: _raises(lambda: anisofilter.AnisoFilter(0, 8))),
    ("bad_samples", lambda: _raises(lambda: anisofilter.AnisoFilter(16, 0))),
    ("bad_derivative", lambda: _raises(lambda: _a().footprint((0.0, 0.0), (0.0, 0.0)))),
    ("type", lambda: isinstance(_a().footprint((0.1, 0.0), (0.0, 0.2)), tuple)),
    ("det", lambda: _a().weights(2.0) == _a().weights(2.0)),
    ("nan", lambda: _raises(lambda: _a().weights(float('nan')))),
    ("no_mut", lambda: _a().weights(3.0) is not None),
    ("sample", lambda: isinstance(_a().sample([[0.5] * 4 for _ in range(4)], (1.5, 1.5), (0.1, 0.0), (0.0, 0.2)), float)),
    ("ratio_grow", lambda: _a().footprint((0.01, 0.0), (0.0, 1.0))[1] > 1.0),
    ("float", lambda: isinstance(_a().footprint((0.1, 0.0), (0.0, 0.2))[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
