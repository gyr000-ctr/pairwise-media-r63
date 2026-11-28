"""题面全约束测试：仅标准库，cd mipgen && python -m pytest tests -q。"""

import math
import random
import time

import pytest

import mipgen


# ---------------------------------------------------------------------- 工具
def _box_reference(lin):
    """逐像素 2x2 面积平均参考（奇数边复制最后一行/列）。"""
    h, w = len(lin), len(lin[0])
    nh, nw = (h + 1) // 2, (w + 1) // 2
    out = [[0.0] * nw for _ in range(nh)]
    for j in range(nh):
        r1 = min(2 * j + 1, h - 1)
        for i in range(nw):
            c1 = min(2 * i + 1, w - 1)
            out[j][i] = (lin[2 * j][2 * i] + lin[2 * j][c1]
                         + lin[r1][2 * i] + lin[r1][c1]) * 0.25
    return out


def _kernel_response(offsets, weights, f):
    """一维核在频率 f（cycles/源像素）的幅度响应。"""
    re = sum(w * math.cos(2 * math.pi * f * (o - 0.5))
             for o, w in zip(offsets, weights))
    im = sum(w * math.sin(2 * math.pi * f * (o - 0.5))
             for o, w in zip(offsets, weights))
    return math.hypot(re, im)


@pytest.fixture(scope="module")
def gen():
    random.seed(42)
    return mipgen.MipGen()


# ------------------------------------------------------------- 1. 级数与尺寸
@pytest.mark.parametrize("w,h", [(1, 1), (2, 2), (3, 3), (4, 4), (5, 3),
                                 (7, 5), (8, 8), (13, 9), (31, 17), (320, 320)])
def test_levels_formula(gen, w, h):
    assert gen.levels(w, h) == math.floor(math.log2(max(w, h))) + 1
    assert isinstance(gen.levels(w, h), int)


def test_chain_dimensions_odd(gen):
    chain = gen.build([[0.5] * 5 for _ in range(3)])
    dims = [(len(l), len(l[0])) for l in chain]
    assert dims == [(3, 5), (2, 3), (1, 2)]  # floor(log2 5)+1 = 3


# ------------------------------------------------- 2. box 与逐像素参考 <=1e-12
@pytest.mark.parametrize("w,h", [(1, 1), (2, 2), (3, 3), (4, 4), (5, 3),
                                 (7, 5), (13, 9), (16, 16), (31, 17)])
def test_box_matches_pixelwise_reference(gen, w, h):
    img = [[random.random() for _ in range(w)] for _ in range(h)]
    chain = gen.build_linear(img, mode="box")
    ref = [[gen.to_linear(v) for v in row] for row in img]
    for lev in range(1, len(chain)):
        ref = _box_reference(ref)
        assert len(chain[lev]) == len(ref)
        assert len(chain[lev][0]) == len(ref[0])
        for got_row, ref_row in zip(chain[lev], ref):
            for a, b in zip(got_row, ref_row):
                assert abs(a - b) <= 1e-12


# ------------------------------------------------------- 3. sRGB 线性化与往返
def test_srgb_endpoints_and_roundtrip(gen):
    assert abs(gen.to_linear(0.0)) < 1e-15
    assert abs(gen.to_linear(1.0) - 1.0) < 1e-15
    assert isinstance(gen.to_linear(0.5), float)
    worst = max(abs(gen.from_linear(gen.to_linear(x / 1000.0)) - x / 1000.0)
                for x in range(1001))
    assert worst <= 1e-6


def test_averaging_done_in_linear_space(gen):
    # 常数 sRGB 图：线性空间平均后各级线性值严格不变
    lin_c = gen.to_linear(0.3)
    chain = gen.build_linear([[0.3] * 4 for _ in range(4)])
    for lev in chain:
        for row in lev:
            for v in row:
                assert abs(v - lin_c) < 1e-15


# --------------------------------------------- 4. Kaiser 泄漏比 box 低 >=3 dB
def test_kaiser_leakage_kernel_level(gen):
    offsets, weights = gen._kaiser_kernel(2.0, 2)
    assert abs(sum(weights) - 1.0) < 1e-14            # 直流增益
    assert all(w >= 0.0 for w in weights)             # 非负（凸组合）
    # 整个混叠带（新奈奎斯特之上）任意频点优势 >= 3 dB
    for k in range(251, 500):
        f = k / 1000.0
        box_h = abs(math.cos(math.pi * f))
        kaiser_h = _kernel_response(offsets, weights, f)
        assert 20.0 * math.log10(box_h / kaiser_h) >= 3.0


def test_kaiser_leakage_signal_level(gen):
    # 可测的端到端泄漏：混叠带正弦经一级降采样后的基频透过率
    def leakage(mode, f, n=256):
        img = [[0.5 + 0.45 * math.sin(2 * math.pi * f * x) for x in range(n)]
               for _ in range(8)]
        lin_in = [[gen.to_linear(v) for v in row] for row in img]
        out = gen.build_linear(img, mode=mode)[1][-1]
        fout = 2 * f
        m = len(out)
        cc = sum(math.cos(2 * math.pi * fout * i) ** 2 for i in range(m))
        ss = sum(math.sin(2 * math.pi * fout * i) ** 2 for i in range(m))
        cs = sum(math.sin(2 * math.pi * fout * i) * math.cos(2 * math.pi * fout * i)
                 for i in range(m))
        x = sum(v * math.cos(2 * math.pi * fout * i) for i, v in enumerate(out))
        y = sum(v * math.sin(2 * math.pi * fout * i) for i, v in enumerate(out))
        det = cc * ss - cs * cs
        amp = math.hypot((ss * x - cs * y) / det, (cc * y - cs * x) / det)
        cc0 = sum(math.cos(2 * math.pi * f * i) ** 2 for i in range(n))
        ss0 = sum(math.sin(2 * math.pi * f * i) ** 2 for i in range(n))
        cs0 = sum(math.sin(2 * math.pi * f * i) * math.cos(2 * math.pi * f * i)
                  for i in range(n))
        x0 = sum(v * math.cos(2 * math.pi * f * i) for i, v in enumerate(lin_in[0]))
        y0 = sum(v * math.sin(2 * math.pi * f * i) for i, v in enumerate(lin_in[0]))
        d0 = cc0 * ss0 - cs0 * cs0
        in_amp = math.hypot((ss0 * x0 - cs0 * y0) / d0, (cc0 * y0 - cs0 * x0) / d0)
        return amp / in_amp

    for f in (0.3, 0.35, 0.375, 0.4):
        assert 20.0 * math.log10(leakage("box", f) / leakage("kaiser", f)) >= 3.0


def test_both_modes_selectable(gen):
    img = [[random.random() for _ in range(8)] for _ in range(8)]
    assert gen.build(img, mode="box") != gen.build(img, mode="kaiser")


# ------------------------------------------- 5. 三线性级选择：权重和为 1
def test_select_weights_sum_to_one(gen):
    n = 6
    for k in range(1, 400):
        rho = 2.0 ** (k / 100.0)          # lambda 从 0.01 到 4
        wts = gen.select((rho, 0.0), (0.0, rho), n)
        assert abs(sum(wts.values()) - 1.0) <= 1e-12
        assert len(wts) <= 2
        idxs = sorted(wts)
        if len(idxs) == 2:
            assert idxs[1] == idxs[0] + 1
            assert 0.0 <= wts[idxs[0]] <= 1.0


def test_select_clamping_and_integer_levels(gen):
    assert gen.select((0.0, 0.0), (0.0, 0.0), 4) == {0: 1.0}
    assert gen.select((100.0, 0.0), (0.0, 100.0), 4) == {3: 1.0}
    # rho=2 -> lambda=1 -> 单级 1
    assert gen.select((2.0, 0.0), (0.0, 2.0), 5) == {1: 1.0}
    wts = gen.select((2.0 ** 1.5, 0.0), (0.0, 2.0 ** 1.5), 5)
    assert set(wts) == {1, 2}
    assert abs(wts[1] - 0.5) < 1e-12 and abs(wts[2] - 0.5) < 1e-12


# ------------------------------------------------- 6. 能量与 0 级平均一致
@pytest.mark.parametrize("w,h", [(32, 32), (64, 16), (128, 128)])
def test_energy_conserved_pow2(gen, w, h):
    img = [[random.random() for _ in range(w)] for _ in range(h)]
    for mode in ("box", "kaiser"):
        chain = gen.build_linear(img, mode=mode)
        base = sum(sum(r) for r in chain[0]) / (w * h)
        for lev in chain:
            mean = sum(sum(r) for r in lev) / (len(lev) * len(lev[0]))
            assert abs(mean - base) <= 1e-9


@pytest.mark.parametrize("w,h", [(5, 5), (7, 3), (13, 9), (31, 17), (3, 3)])
def test_first_level_area_energy(gen, w, h):
    img = [[random.random() for _ in range(w)] for _ in range(h)]
    base = sum(sum(r) for r in gen.build_linear(img)[0])
    for mode in ("box", "kaiser"):
        chain = gen.build_linear(img, mode=mode)
        e = gen.area_energy(chain[1], w, h, 1, linear=False)
        assert abs(e - base) <= 1e-9


def test_constant_image_preserved_all_levels(gen):
    c = 0.37
    for w, h in [(5, 5), (13, 9), (31, 17)]:
        for mode in ("box", "kaiser"):
            chain = gen.build([[c] * w for _ in range(h)], mode=mode)
            last = chain[-1]
            mean = sum(sum(r) for r in last) / (len(last) * len(last[0]))
            assert abs(mean - c) <= 1e-9


# ------------------------------------------------------------ 7. 性能 <600ms
def test_performance_100k(gen):
    img = [[random.random() for _ in range(320)] for _ in range(320)]  # 102400 px
    for mode in ("box", "kaiser"):
        t0 = time.perf_counter()
        gen.build(img, mode=mode)
        assert (time.perf_counter() - t0) * 1000.0 < 600.0


# ------------------------------------------------------- 8. 非法输入可区分
def test_illegal_images_distinct_errors(gen):
    good = [[0.5] * 4 for _ in range(4)]
    cases = {
        "empty": lambda: gen.build([]),
        "empty_row": lambda: gen.build([[]]),
        "ragged": lambda: gen.build([[0.1, 0.2], [0.3]]),
        "nan": lambda: gen.build([[float("nan")]]),
        "inf": lambda: gen.build([[float("inf")]]),
        "negative": lambda: gen.build([[-0.01]]),
        "over_one": lambda: gen.build([[1.01]]),
        "wrong_type": lambda: gen.build([["x"]]),
        "not_list": lambda: gen.build(((0.5,),)),
        "bad_mode": lambda: gen.build(good, mode="gauss"),
        "bad_beta": lambda: gen.build(good, mode="kaiser", kaiser_beta=0.0),
        "bad_radius": lambda: gen.build(good, mode="kaiser", kaiser_radius=0),
    }
    messages = set()
    for name, fn in cases.items():
        with pytest.raises(mipgen.MipError):
            fn()
        try:
            fn()
        except mipgen.MipError as exc:
            messages.add(str(exc))
    # 不同类别的错误信息可区分
    assert len(messages) >= 6
    assert issubclass(mipgen.MipError, ValueError)


def test_levels_and_select_validation(gen):
    with pytest.raises(mipgen.MipError):
        gen.levels(0, 4)
    with pytest.raises(mipgen.MipError):
        gen.levels(4.0, 4)
    with pytest.raises(mipgen.MipError):
        gen.select((1.0, 0.0), (0.0, 1.0), 0)
    with pytest.raises(mipgen.MipError):
        gen.select((1.0,), (0.0, 1.0), 3)


# ------------------------------------------------- 9. 不改输入 / 确定性 / 类型
def test_no_mutation_determinism_types(gen):
    import copy
    src = [[random.random() for _ in range(6)] for _ in range(6)]
    snap = copy.deepcopy(src)
    out = gen.build(src)
    assert src == snap                       # 输入未被修改
    assert gen.build(src) == gen.build(src)  # 确定性
    assert isinstance(out, list) and isinstance(out[0], list)
    assert all(isinstance(v, float) for row in out[0] for v in row)
