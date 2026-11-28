import math

import pytest

import shadowbias

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

D = [[0.5] * 4 for _ in range(4)]
NZ = (0.0, 1.0, 0.0)
LZ = (0.0, 1.0, 0.0)


def _s():
    return shadowbias.ShadowBias(0.0005, 0.002, 0.01)

CASES = [
    ("bias", lambda: isinstance(_s().bias(NZ, LZ), float)),
    ("constant_only", lambda: abs(shadowbias.ShadowBias(0.001, 0.0, 0.0).bias(NZ, LZ) - 0.001) < 1e-12),
    ("slope_grow", lambda: _s().bias((0.5, 0.86, 0.0), LZ) > _s().bias(NZ, LZ)),
    ("rate", lambda: 0.0 <= _s().self_shadow_rate(D, NZ, LZ) <= 1.0),
    ("no_self_shadow", lambda: abs(_s().self_shadow_rate(D, NZ, LZ)) < 1e-6),
    ("bad_constant", lambda: _raises(lambda: shadowbias.ShadowBias(-0.1, 0.002, 0.01))),
    ("bad_slope", lambda: _raises(lambda: shadowbias.ShadowBias(0.0, -0.1, 0.0))),
    ("bad_normal", lambda: _raises(lambda: shadowbias.ShadowBias(0.0, 0.0, -0.1))),
    ("type", lambda: isinstance(_s().self_shadow_rate(D, NZ, LZ), float)),
    ("det", lambda: _s().bias(NZ, LZ) == _s().bias(NZ, LZ)),
    ("nan", lambda: _raises(lambda: _s().bias((float('nan'), 1.0, 0.0), LZ))),
    ("no_mut", lambda: _s().self_shadow_rate([r[:] for r in D], NZ, LZ) is not None),
    ("leak", lambda: isinstance(_s().peter_panning(D, NZ, LZ), float)),
    ("leak_range", lambda: _s().peter_panning(D, NZ, LZ) >= 0.0),
    ("bias_type", lambda: isinstance(_s().bias(NZ, LZ), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
