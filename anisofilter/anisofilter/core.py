"""anisofilter 核心 API（仅标准库）。

椭圆加权各向异性过滤（EWA, Elliptical Weighted Average）：

- ``footprint``：用屏幕空间导数 ``dudx`` / ``dvdy`` 构造纹理空间采样
  足迹。两个导数张成的平行四边形的 Gram 矩阵经特征分解得到椭圆，
  椭圆的两个轴长取对应特征值平方根的 2 倍（全直径），轴比与解析式
  完全一致。
- ``weights``：沿椭圆长轴按长短轴比自适应布点（数量有上限），用
  沿长轴的高斯核加权并归一化，权重和恒为 1。
- ``sample``：沿椭圆长轴放置若干双线性采样点做 EWA 过滤；各向同性
  （轴比为 1）时退化为单次双线性采样；``lod_bias`` 只整体缩放足迹，
  偏置越大足迹越宽、结果越模糊，且不改变轴比与采样数。
"""

import math

__all__ = ["AnisoFilter"]

# 秩亏（某方向导数为零）时，短轴夹紧到的最小长度，避免除零。
_MIN_AXIS = 1e-12


def _finite(v):
    return isinstance(v, (int, float)) and math.isfinite(v)


def _check_scalar(v, name):
    if not _finite(v):
        raise ValueError("%s 必须是有限实数，收到 %r" % (name, v))


def _check_vec(v, name):
    if not isinstance(v, (tuple, list)) or len(v) != 2:
        raise ValueError("%s 必须是长度为 2 的向量，收到 %r" % (name, v))
    a, b = v
    if not (_finite(a) and _finite(b)):
        raise ValueError("%s 的分量必须是有限实数，收到 %r" % (name, v))


class AnisoFilter:
    def __init__(self, max_aniso, samples):
        """构造。

        参数：
            max_aniso: 最大各向异性度（长轴 / 短轴的夹紧上限），必须 >= 1。
            samples: 沿长轴的最大采样点数，必须 >= 1。
        """
        if not _finite(max_aniso) or max_aniso < 1.0:
            raise ValueError("max_aniso 必须 >= 1，收到 %r" % (max_aniso,))
        if not isinstance(samples, int) or isinstance(samples, bool) or samples < 1:
            raise ValueError("samples 必须是 >= 1 的整数，收到 %r" % (samples,))
        self.max_aniso = float(max_aniso)
        self.samples = samples
        self._cache = {}

    # ------------------------------------------------------------------
    # 足迹
    # ------------------------------------------------------------------
    def footprint(self, dudx, dvdy):
        """由屏幕空间导数构造椭圆足迹。

        导数向量 p = (du/dx, dv/dx)、q = (du/dy, dv/dy) 张成纹理空间的
        平行四边形；其 Gram 矩阵 G = [[p·p, p·q], [p·q, q·q]] 的特征值
        即椭圆两半轴的平方。

        返回 (minor, major)：椭圆短轴、长轴的全长度（2*sqrt(特征值)），
        均为 float 且 major >= minor。
        """
        _check_vec(dudx, "dudx")
        _check_vec(dvdy, "dvdy")
        px, py = float(dudx[0]), float(dudx[1])
        qx, qy = float(dvdy[0]), float(dvdy[1])
        if px == 0.0 and py == 0.0 and qx == 0.0 and qy == 0.0:
            raise ValueError("导数全为零，无法构造采样足迹")

        a = px * px + py * py          # p·p
        b = px * qx + py * qy          # p·q
        c = qx * qx + qy * qy          # q·q
        tr = a + c
        disc = math.sqrt(max(0.0, (a - c) * (a - c) + 4.0 * b * b))
        # 解析特征值，先减后加，保证非负
        lam_min = 0.5 * (tr - disc)
        lam_max = 0.5 * (tr + disc)
        if lam_min < 0.0:
            lam_min = 0.0

        minor = 2.0 * math.sqrt(max(lam_min, _MIN_AXIS * _MIN_AXIS))
        major = 2.0 * math.sqrt(max(lam_max, _MIN_AXIS * _MIN_AXIS))
        if major < minor:
            major = minor
        return (minor, major)

    # ------------------------------------------------------------------
    # 权重
    # ------------------------------------------------------------------
    def weights(self, ratio):
        """按长短轴比自适应生成沿长轴的归一化高斯权重。

        采样数 n = min(samples, ceil(min(ratio, max_aniso)))，随轴比
        自适应且不超过构造时给定的上限。权重关于长轴中心对称，和为 1。
        返回 tuple（不可变，多次调用复用缓存）。
        """
        if not _finite(ratio):
            raise ValueError("轴比必须是有限实数，收到 %r" % (ratio,))
        if ratio < 1.0:
            raise ValueError("轴比必须 >= 1，收到 %r" % (ratio,))

        r = min(ratio, self.max_aniso)
        n = min(self.samples, max(1, int(math.ceil(r))))
        cached = self._cache.get(n)
        if cached is not None:
            return cached

        if n == 1:
            w = (1.0,)
        else:
            # 采样点在 [-1, 1] 上等距；EWA 高斯核 exp(-2 t^2)，
            # 端点权重约为中心的 13.5%，核有限且形状不随 n 退化。
            raw = []
            for i in range(n):
                t = (2.0 * i / (n - 1)) - 1.0
                raw.append(math.exp(-2.0 * t * t))
            s = sum(raw)
            w = tuple(x / s for x in raw)
        self._cache[n] = w
        return w

    # ------------------------------------------------------------------
    # 过滤采样
    # ------------------------------------------------------------------
    def sample(self, texture, uv, dudx, dvdy, lod_bias=0.0):
        """对二维纹理做一次椭圆加权各向异性过滤采样。

        参数：
            texture: 行优先二维序列 texture[v][u]，元素为数值。
            uv: 采样中心 (u, v)，纹理像素坐标（像素中心在整数坐标）。
            dudx, dvdy: 屏幕空间导数（同 footprint）。
            lod_bias: LOD 偏置（对数 2 空间）。足迹整体乘以
                2**lod_bias：偏置越大足迹越宽、结果越模糊；轴比与
                采样点数不变。
        """
        _check_vec(uv, "uv")
        _check_scalar(lod_bias, "lod_bias")

        minor, major = self.footprint(dudx, dvdy)
        ratio = major / minor

        # 各向同性：精确退化为双线性
        if ratio <= 1.0 + 1e-12:
            return self._bilinear(texture, float(uv[0]), float(uv[1]))

        ratio = min(ratio, self.max_aniso)
        w = self.weights(ratio)
        n = len(w)

        # LOD 偏置：整体缩放足迹（单调增加模糊度，不影响轴比/采样数）
        scale = 2.0 ** lod_bias
        half = 0.5 * major * scale

        # 长轴方向（Gram 矩阵最大特征值对应的特征向量，单位化）
        px, py = float(dudx[0]), float(dudx[1])
        qx, qy = float(dvdy[0]), float(dvdy[1])
        a = px * px + py * py
        b = px * qx + py * qy
        c = qx * qx + qy * qy
        lam_max = 0.5 * (a + c + math.sqrt(max(0.0, (a - c) ** 2 + 4.0 * b * b)))
        # (a - lam)*x + b*y = 0；b 为零时长轴沿 p 方向
        if b != 0.0:
            dx, dy = b, (lam_max - a)
        else:
            dx, dy = px, py
        norm = math.hypot(dx, dy)
        if norm == 0.0:
            dx, dy = 1.0, 0.0
        else:
            dx /= norm
            dy /= norm

        u0, v0 = float(uv[0]), float(uv[1])
        acc = 0.0
        if n == 1:
            return self._bilinear(texture, u0, v0)
        for i in range(n):
            t = (2.0 * i / (n - 1)) - 1.0
            off = t * half
            acc += w[i] * self._bilinear(texture, u0 + dx * off, v0 + dy * off)
        return acc

    # ------------------------------------------------------------------
    def _bilinear(self, texture, u, v):
        """双线性采样，坐标越界按 clamp-to-edge 处理。"""
        h = len(texture)
        w = len(texture[0]) if h else 0
        if w == 0:
            raise ValueError("纹理为空")

        if u <= 0.0:
            u0 = u1 = 0
            fu = 0.0
        elif u >= w - 1:
            u0 = u1 = w - 1
            fu = 0.0
        else:
            u0 = int(u)
            u1 = u0 + 1
            fu = u - u0

        if v <= 0.0:
            v0 = v1 = 0
            fv = 0.0
        elif v >= h - 1:
            v0 = v1 = h - 1
            fv = 0.0
        else:
            v0 = int(v)
            v1 = v0 + 1
            fv = v - v0

        i00 = float(texture[v0][u0])
        i01 = float(texture[v0][u1])
        i10 = float(texture[v1][u0])
        i11 = float(texture[v1][u1])
        top = i00 * (1.0 - fu) + i01 * fu
        bot = i10 * (1.0 - fu) + i11 * fu
        return top * (1.0 - fv) + bot * fv
