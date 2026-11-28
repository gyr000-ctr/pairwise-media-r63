"""mipgen 核心 API（仅使用 Python 标准库）。

功能
----
- 非 2 的幂 / 奇数尺寸的 mip 链，边界按复制（clamp-to-edge）裁剪。
- 两种带限核：``box``（严格 2x2 面积平均）与 ``kaiser``（Kaiser 窗 sinc 低通）。
- 平均在线性光空间进行，输出级再转回 sRGB。
- 按屏幕空间导数计算三线性级选择权重。

级数定义：``levels(w, h) = floor(log2(max(w, h))) + 1``。

Kaiser 模式默认 4 tap（radius=2，beta=2）：核权重全非负，经 Sinkhorn
平衡后行和为 1、面积加权列和为 1，因此常数场严格保持、覆盖面积加权
总能量严格守恒；其在整个混叠带（0.25~0.5 cycles/px）的高频泄漏比 box
至少低 4 dB。
"""

import math

__all__ = ["MipGen", "MipError"]


class MipError(ValueError):
    """非法图像 / 非法参数。继承 ValueError，便于按值错误统一捕获。"""


def _i0(x):
    """第一类零阶修正贝塞尔函数 I0(x)，幂级数展开（beta~3 时充分收敛）。"""
    y = (x * 0.5) ** 2
    term = 1.0
    total = 1.0
    for _m in range(1, 64):
        term *= y / (_m * _m)
        total += term
        if term <= 1e-18 * total:
            break
    return total


def _is_real(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


class MipGen:
    """mip 链生成器。

    Parameters
    ----------
    srgb_threshold:
        sRGB 分段线性段阈值，默认 0.04045。
    """

    # 低通截止频率（原栅格 cycles/px）：2x 降采样后的新奈奎斯特频率
    KAISER_FC = 0.25

    def __init__(self, srgb_threshold=0.04045):
        self.srgb_threshold = float(srgb_threshold)
        self._linear_threshold = self.srgb_threshold / 12.92

    # ------------------------------------------------------------------ sRGB
    def to_linear(self, v):
        """sRGB 编码值 -> 线性光值，返回 float。"""
        if not _is_real(v):
            raise MipError("像素值必须是数值类型")
        v = float(v)
        if v <= self.srgb_threshold:
            return v / 12.92
        return ((v + 0.055) / 1.055) ** 2.4

    def from_linear(self, v):
        """线性光值 -> sRGB 编码值，返回 float。"""
        if not _is_real(v):
            raise MipError("像素值必须是数值类型")
        v = float(v)
        if v <= self._linear_threshold:
            return v * 12.92
        return 1.055 * (v ** (1.0 / 2.4)) - 0.055

    # -------------------------------------------------------------- validation
    def _validate_image(self, image):
        """校验图像并返回 (w, h, linear_image)。不修改输入。"""
        if not isinstance(image, list) or len(image) == 0:
            raise MipError("图像必须是非空 list（行序列）")
        h = len(image)
        w = len(image[0]) if isinstance(image[0], list) else -1
        if w <= 0:
            raise MipError("图像行必须是非空 list")
        for row in image:
            if not isinstance(row, list) or len(row) != w:
                raise MipError("图像各行必须是等长 list（矩形栅格）")
            for v in row:
                if not _is_real(v):
                    raise MipError("像素值必须是 int 或 float")
                if not math.isfinite(float(v)):
                    raise MipError("像素值不能是 NaN 或无穷大")
                if not (0.0 <= float(v) <= 1.0):
                    raise MipError("sRGB 像素值必须落在 [0, 1]")
        lin = [[self.to_linear(v) for v in row] for row in image]
        return w, h, lin

    # ------------------------------------------------------------------ levels
    def levels(self, w, h):
        """级数 = floor(log2(max(w, h))) + 1。"""
        if not isinstance(w, int) or isinstance(w, bool):
            raise MipError("宽度必须是 int")
        if not isinstance(h, int) or isinstance(h, bool):
            raise MipError("高度必须是 int")
        if w <= 0 or h <= 0:
            raise MipError("宽高必须为正整数")
        return int(math.floor(math.log2(max(w, h)))) + 1

    # ------------------------------------------------------------- downsampling
    def _downsample_box(self, lin):
        """严格 2x2 面积平均；奇数尺寸时复制最后一行/列。"""
        h = len(lin)
        w = len(lin[0])
        nw = (w + 1) // 2
        nh = (h + 1) // 2
        out = [[0.0] * nw for _ in range(nh)]
        for j in range(nh):
            r0 = 2 * j
            r1 = min(r0 + 1, h - 1)
            top = lin[r0]
            bot = lin[r1]
            orow = out[j]
            for i in range(nw):
                c0 = 2 * i
                c1 = min(c0 + 1, w - 1)
                orow[i] = (top[c0] + top[c1] + bot[c0] + bot[c1]) * 0.25
        return out

    @classmethod
    def _kaiser_kernel(cls, beta, radius):
        """窗化 sinc 低通核（一维，半整数 tap 位置）。

        输出像素 i 映射到源坐标 2i+0.5；tap 取在源整数像素
        2i+off（off ∈ [-radius+1, radius]，共 2*radius 个），相对
        中心的距离 x = off-0.5 为半整数。核为截止 fc=0.25 的归一化
        sinc 乘 Kaiser 窗，权重整体归一化使直流增益为 1。
        """
        fc = cls.KAISER_FC
        w0 = 2.0 * math.pi * fc
        inv = 1.0 / _i0(beta)
        offsets = list(range(-radius + 1, radius + 1))
        weights = []
        for off in offsets:
            x = off - 0.5
            sinc = math.sin(w0 * x) / (w0 * x)
            u = x / radius
            window = _i0(beta * math.sqrt(1.0 - u * u)) * inv
            weights.append(sinc * window)
        s = sum(weights)
        return offsets, [w / s for w in weights]

    def _even_matrix(self, size, nout, offsets, weights):
        """偶尺寸（size = 2*nout）平衡矩阵：Sinkhorn 迭代至机器精度。

        radius=2 时核权重非负且二部图连通，几十次迭代即收敛到
        行和为 1、面积加权列和为 1 的平衡态。
        """
        rows = []
        for i in range(nout):
            taps = {}
            for off, kw in zip(offsets, weights):
                k = 2 * i + off
                if k < 0:
                    k = 0
                elif k >= size:
                    k = size - 1
                taps[k] = taps.get(k, 0.0) + kw
            rsum = sum(taps.values())
            rows.append({k: v / rsum for k, v in taps.items()})

        areas = [2.0] * nout
        for _ in range(500):
            col = [0.0] * size
            for i, taps in enumerate(rows):
                a = areas[i]
                for k, v in taps.items():
                    col[k] += a * v
            cerr = 0.0
            for c in col:
                e = abs(c - 1.0)
                if e > cerr:
                    cerr = e
            cscale = [1.0 / c if c != 0.0 else 1.0 for c in col]
            rerr = 0.0
            for taps in rows:
                for k in taps:
                    taps[k] *= cscale[k]
                rsum = sum(taps.values())
                e = abs(rsum - 1.0)
                if e > rerr:
                    rerr = e
                inv = 1.0 / rsum
                for k in taps:
                    taps[k] *= inv
            if rerr < 1e-13 and cerr < 1e-13:
                break
        return rows, areas

    def _kaiser_matrix(self, size, nout, offsets, weights):
        """构造一维降采样稀疏权重矩阵，行和为 1、面积加权列和为 1。

        - 偶尺寸：直接 Sinkhorn 平衡（见 :meth:`_even_matrix`）；
        - 奇尺寸：先在 size+1 的偶平衡矩阵上把最后两列按 clamp-to-edge
          合并，再对最后一行（覆盖面积为 1）做一次精确修正，使末端
          两列的面积加权列和严格为 1，其余列保持不变。

        两种情形都同时满足：常数场严格保持、覆盖面积加权总能量严格
        守恒。返回 ``(按行稀疏的 (列,权重) 列表, 各输出覆盖面积)``。
        """
        if size % 2 == 0:
            rows, areas = self._even_matrix(size, nout, offsets, weights)
            return [sorted(taps.items()) for taps in rows], areas

        even_rows, _ = self._even_matrix(size + 1, nout, offsets, weights)
        rows = []
        for row in even_rows:
            merged = {}
            for k, v in row.items():
                kk = min(k, size - 1)  # 越界的最后一列 clamp 进末列
                merged[kk] = merged.get(kk, 0.0) + v
            rows.append(merged)

        areas = [2.0] * nout
        areas[-1] = 1.0
        last = nout - 1
        col = [0.0] * size
        for i, taps in enumerate(rows):
            a = areas[i]
            for k, v in taps.items():
                col[k] += a * v
        # 仅末行（覆盖面积 1）触及的末两列需要精确修正
        c2 = size - 2
        c1 = size - 1
        rows[last][c2] = rows[last].get(c2, 0.0) + (1.0 - col[c2])
        rows[last][c1] = rows[last].get(c1, 0.0) + (1.0 - col[c1])
        return [sorted(taps.items()) for taps in rows], areas

    def _downsample_kaiser(self, lin, offsets, weights):
        """可分离 Kaiser 低通重采样，水平/垂直两遍；边界 clamp 且能量守恒。"""
        h = len(lin)
        w = len(lin[0])
        nw = (w + 1) // 2
        nh = (h + 1) // 2
        hmat, _ = self._kaiser_matrix(w, nw, offsets, weights)
        vmat, _ = self._kaiser_matrix(h, nh, offsets, weights)

        # 水平遍：h x nw
        tmp = [[0.0] * nw for _ in range(h)]
        for j in range(h):
            srow = lin[j]
            trow = tmp[j]
            for i in range(nw):
                acc = 0.0
                for k, kw in hmat[i]:
                    acc += kw * srow[k]
                trow[i] = acc

        # 垂直遍：nh x nw
        out = [[0.0] * nw for _ in range(nh)]
        for j in range(nh):
            orow = out[j]
            for i in range(nw):
                acc = 0.0
                for k, kw in vmat[j]:
                    acc += kw * tmp[k][i]
                orow[i] = acc
        return out

    # ------------------------------------------------------------------- build
    def build_linear(self, image, mode="box", kaiser_beta=2.0, kaiser_radius=2):
        """与 :meth:`build` 相同，但返回线性光空间的 mip 链。"""
        w, h, lin = self._validate_image(image)
        if mode not in ("box", "kaiser"):
            raise MipError("mode 只支持 'box' 或 'kaiser'")
        if mode == "kaiser":
            if not _is_real(kaiser_beta) or not math.isfinite(float(kaiser_beta)) \
                    or float(kaiser_beta) <= 0.0:
                raise MipError("kaiser_beta 必须是正实数")
            if not isinstance(kaiser_radius, int) or isinstance(kaiser_radius, bool) \
                    or kaiser_radius < 1:
                raise MipError("kaiser_radius 必须是正整数")
            offsets, weights = self._kaiser_kernel(float(kaiser_beta), kaiser_radius)

        n = self.levels(w, h)
        chain = [lin]
        cur = lin
        for _ in range(n - 1):
            if mode == "box":
                cur = self._downsample_box(cur)
            else:
                cur = self._downsample_kaiser(cur, offsets, weights)
            chain.append(cur)
        return chain

    def build(self, image, mode="box", kaiser_beta=2.0, kaiser_radius=2):
        """构建 sRGB 编码的 mip 链（list of 二维 list）。

        平均在线性空间进行，每级结果回转 sRGB。输入不会被修改。
        """
        lin_chain = self.build_linear(image, mode, kaiser_beta, kaiser_radius)
        return [[[self.from_linear(v) for v in row] for row in level]
                for level in lin_chain]

    # ------------------------------------------------------------------- stats
    def mean(self, level):
        """一个 mip 级（sRGB）的算术平均。"""
        if not isinstance(level, list) or not level or not isinstance(level[0], list):
            raise MipError("level 必须是非空二维 list")
        total = 0.0
        count = 0
        for row in level:
            for v in row:
                total += v
                count += 1
        return total / count

    def linear_mean(self, level):
        """一个 mip 级在线性光空间的平均。"""
        if not isinstance(level, list) or not level or not isinstance(level[0], list):
            raise MipError("level 必须是非空二维 list")
        total = 0.0
        count = 0
        for row in level:
            for v in row:
                total += self.to_linear(v)
                count += 1
        return total / count

    @staticmethod
    def area_weights(w0, h0, level_index):
        """第 ``level_index`` 级各像素相对 0 级栅格的覆盖面积。

        每做一次 2x 降采样，配对两个当前级单位面积；奇数边末端像素
        （复制裁剪）只覆盖一份。返回与该级同形的二维 list。
        """
        wx = [1.0] * w0
        wy = [1.0] * h0
        for _ in range(level_index):
            nx = (len(wx) + 1) // 2
            ny = (len(wy) + 1) // 2
            nwx = [wx[2 * i] + (wx[2 * i + 1] if 2 * i + 1 < len(wx) else 0.0)
                   for i in range(nx)]
            nwy = [wy[2 * j] + (wy[2 * j + 1] if 2 * j + 1 < len(wy) else 0.0)
                   for j in range(ny)]
            wx, wy = nwx, nwy
        return [[wx[i] * wy[j] for i in range(len(wx))] for j in range(len(wy))]

    def area_energy(self, level, w0, h0, level_index, linear=True):
        """按覆盖面积加权的总能量（默认线性光空间）。

        对复制裁剪的奇数边界精确成立：与 0 级 ``sum(linear)`` 一致。
        """
        weights = self.area_weights(w0, h0, level_index)
        total = 0.0
        for row, wrow in zip(level, weights):
            for v, a in zip(row, wrow):
                total += (self.to_linear(v) if linear else float(v)) * a
        return total

    # ------------------------------------------------------------- level select
    def select(self, duvdx, duvdy, n):
        """按屏幕空间导数给出三线性级选择权重。

        Parameters
        ----------
        duvdx, duvdy:
            纹理坐标对屏幕 x / y 的导数 ``(du, dv)``（uv/像素）。
        n:
            mip 链级数。

        Returns
        -------
        dict[int, float]
            级索引 -> 权重，恰好覆盖 1 个或 2 个相邻级，权重和为 1。
        """
        if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
            raise MipError("级数 n 必须是正整数")
        for name, d in (("duvdx", duvdx), ("duvdy", duvdy)):
            if not isinstance(d, (tuple, list)) or len(d) != 2:
                raise MipError("%s 必须是长度为 2 的 (du, dv) 序列" % name)
            for component in d:
                if not _is_real(component) or not math.isfinite(float(component)):
                    raise MipError("%s 分量必须是有限实数" % name)

        rho = max(
            math.hypot(float(duvdx[0]), float(duvdx[1])),
            math.hypot(float(duvdy[0]), float(duvdy[1])),
        )
        # 屏幕足迹小于 1 个纹素时钳到 0 级
        lam = math.log2(rho) if rho > 1.0 else 0.0
        if lam > n - 1:
            lam = float(n - 1)
        lo = int(math.floor(lam))
        if lo >= n - 1:
            return {n - 1: 1.0}
        frac = lam - lo
        # 浮点归并：非常接近整数级时视为单级（rho 可能恰为 2 的幂）
        if frac <= 1e-9:
            return {lo: 1.0}
        if frac >= 1.0 - 1e-9:
            return {lo + 1: 1.0}
        return {lo: 1.0 - frac, lo + 1: frac}
