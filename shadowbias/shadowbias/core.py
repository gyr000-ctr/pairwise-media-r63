"""shadowbias 核心 API（仅标准库）。

阴影偏移由三部分组成，单位均为光源空间深度单位：

``bias = constant + slope * tan(theta) + normal * [N·L > 0]``

其中 ``N`` 为表面单位法线，``L`` 为指向光源的单位方向，``theta`` 为
``N`` 与 ``L`` 的夹角，因此 ``tan(theta) = sqrt(1 - (N·L)^2) / (N·L)``。
斜率项与表面斜率 ``tan(theta)`` 严格成正比；法线项是沿法线的偏移量
``normal``（沿 ``N`` 投影后的完整模长），其符号由光源方向修正：表面
朝向光源（``N·L > 0``）时取 ``+normal``，背向或与光源垂直时取 0。
总偏移非负，且对固定的 ``(N, L)`` 关于三个参数线性。

自阴影与漏光都基于给定的光源空间深度图（行优先的二维网格，数值越小
越靠近光源）：

* 对每个纹素取 3x3 PCF 邻域（边界按复制裁剪），若存在邻域深度满足
  ``tap + bias < receiver``，则该纹素判定为自阴影。
* 自阴影率 = 自阴影纹素数 / 总纹素数，结果在 ``[0, 1]``；偏移足够大
  （大于等于最深的遮挡深度差）时严格为 0。
* 漏光（peter-panning，必须报告的量）= 零偏移时被判定为自阴影、施加
  当前偏移后却被判定为受光的纹素占零偏移自阴影纹素的比例；无自阴影
  时定义为 0。偏移增大会使其单调不减，这正是"偏移过大导致漏光"。

所有计算是确定性的且不修改输入。
"""

import math
from functools import lru_cache

__all__ = [
    "ShadowBias",
    "ShadowBiasError",
    "InvalidBiasParameterError",
    "InvalidConstantError",
    "InvalidSlopeError",
    "InvalidNormalOffsetError",
    "InvalidVectorError",
    "InvalidDepthMapError",
]


class ShadowBiasError(ValueError):
    """所有 shadowbias 非法输入错误的基类（ValueError 的子类）。"""


class InvalidBiasParameterError(ShadowBiasError):
    """偏移参数非法的基类。"""


class InvalidConstantError(InvalidBiasParameterError):
    """常量偏移非法（必须为有限非负实数）。"""


class InvalidSlopeError(InvalidBiasParameterError):
    """斜率偏移非法（必须为有限非负实数）。"""


class InvalidNormalOffsetError(InvalidBiasParameterError):
    """法线偏移非法（必须为有限非负实数）。"""


class InvalidVectorError(ShadowBiasError):
    """法线或光源方向非法（非 3 维、非有限或零向量）。"""


class InvalidDepthMapError(ShadowBiasError):
    """深度图非法（空、非矩形或包含非有限数值）。"""


def _non_negative(name, value, exc_type):
    """校验有限非负实数参数，返回 float。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise exc_type("%s must be a real number, got %r" % (name, value))
    value = float(value)
    if not math.isfinite(value):
        raise exc_type("%s must be finite, got %r" % (name, value))
    if value < 0.0:
        raise exc_type("%s must be non-negative, got %r" % (name, value))
    return value


def _unit_vector(value, name):
    """校验并归一化 3 维向量。"""
    if isinstance(value, (str, bytes)) or isinstance(value, (float, int)):
        raise InvalidVectorError("%s must be a 3D vector, got %r" % (name, value))
    try:
        components = tuple(value)
    except TypeError:
        raise InvalidVectorError("%s must be a 3D vector, got %r" % (name, value))
    if len(components) != 3:
        raise InvalidVectorError(
            "%s must have 3 components, got %d" % (name, len(components))
        )
    first, second, third = components
    if not (
        _REAL_TYPES.issuperset(map(type, components))
        or (
            isinstance(first, (int, float))
            and isinstance(second, (int, float))
            and isinstance(third, (int, float))
            and not isinstance(first, bool)
            and not isinstance(second, bool)
            and not isinstance(third, bool)
        )
    ):
        for component in components:
            if isinstance(component, bool) or not isinstance(
                component, (int, float)
            ):
                raise InvalidVectorError(
                    "%s must contain real numbers, got %r" % (name, component)
                )
    x = float(first)
    y = float(second)
    z = float(third)
    length_sq = x * x + y * y + z * z
    if not math.isfinite(length_sq):
        for component in (x, y, z):
            if not math.isfinite(component):
                raise InvalidVectorError(
                    "%s must be finite, got %r" % (name, component)
                )
        raise InvalidVectorError("%s is too large to normalize" % name)
    if length_sq == 0.0:
        raise InvalidVectorError("%s must be non-zero" % name)
    inv = 1.0 / math.sqrt(length_sq)
    return (x * inv, y * inv, z * inv)


_REAL_TYPES = frozenset((float, int))


def _finite_row(values, row_index=None):
    """把一行数值冻结为 float 元组，并拒绝非实数、布尔与非有限值。

    快路径在 C 层完成：``map(float, ...)`` + 类型集合判断 + 求和有限性
    检查。只有行和失去有限性时才逐值定位出错的纹素，因此常见输入只需
    一趟 C 循环，而 NaN/Inf 仍会得到带下标的可区分错误。
    """
    try:
        frozen = tuple(map(float, values))
    except (TypeError, ValueError):
        frozen = _scan_real(values, row_index)
    if not _REAL_TYPES.issuperset(map(type, values)):
        frozen = _scan_real(values, row_index)
    if not math.isfinite(sum(frozen)):
        for c, value in enumerate(frozen):
            if not math.isfinite(value):
                raise InvalidDepthMapError(
                    "depth row %r column %d must be finite, got %r"
                    % (row_index, c, value)
                )
    return frozen


def _scan_real(values, row_index):
    """慢路径：逐值校验并返回 float 元组，错误信息带行/列下标。"""
    frozen = []
    for c, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise InvalidDepthMapError(
                "depth row %r column %d must be a real number, got %r"
                % (row_index, c, value)
            )
        frozen.append(float(value))
    return tuple(frozen)


def _copy_row(row):
    """复制一行，用于内容快照（防止调用方的原地修改命中过期结果）。"""
    if isinstance(row, tuple):
        return row  # 元组不可变，可直接保留引用
    try:
        return list(row)
    except TypeError:
        raise InvalidDepthMapError("depth map row is not a sequence")


def _prepare_depth(depth):
    """校验深度图并转换为填充后的 ``_DepthInfo``（不修改输入）。

    ``padded`` 在四周做了边缘复制填充，使 3x3 PCF 无需分支地取邻域。

    性能：热路径只做一次浅拷贝（``tuple(depth)``），再与上次输入行的
    **内容副本**逐行比较。行容器类型一致时该比较在 C 层完成；命中即复用
    上次的校验与填充结果，因此同一张深度图上的重复判定只付一次内容比较。
    副本使比较能发现调用方的原地修改，缓存永不返回过期结果。
    """
    if isinstance(depth, (str, bytes)) or isinstance(depth, (float, int)):
        raise InvalidDepthMapError("depth map must be a 2D sequence of numbers")
    try:
        rows = tuple(depth)
    except TypeError:
        raise InvalidDepthMapError("depth map must be an iterable of rows")
    if not rows:
        raise InvalidDepthMapError("depth map must not be empty")
    if isinstance(rows[0], (str, bytes)):
        raise InvalidDepthMapError("depth map row 0 is not a sequence")

    snapshot = _snapshot
    if (
        snapshot
        and isinstance(rows[0], snapshot[2])
        and rows == snapshot[0]
    ):
        return snapshot[1]

    validated = []
    width = None
    for r, row in enumerate(rows):
        if isinstance(row, (str, bytes)):
            raise InvalidDepthMapError("depth map row %d is not a sequence" % r)
        try:
            values = tuple(row)
        except TypeError:
            raise InvalidDepthMapError("depth map row %d is not a sequence" % r)
        if not values:
            raise InvalidDepthMapError("depth map rows must not be empty")
        if width is None:
            width = len(values)
        elif len(values) != width:
            raise InvalidDepthMapError(
                "depth map is ragged: row %d has %d values, expected %d"
                % (r, len(values), width)
            )
        validated.append(_finite_row(values, r))

    height = len(validated)
    # 水平方向复制首尾列，使下标 c-1/c/c+1 恒有效；再复制首尾行。
    padded = tuple((row[0],) + row + (row[-1],) for row in validated)
    padded = (padded[0],) + padded + (padded[-1],)
    info = _DepthInfo(height, width, padded)

    _snapshot[:] = [tuple(_copy_row(row) for row in rows), info, type(rows[0])]
    return info


# 最近一次成功校验的 (输入行内容副本, _DepthInfo, 行容器类型)。
_snapshot = []


@lru_cache(maxsize=32)
def _shadow_mask(padded, height, width, bias):
    """返回每个纹素在给定偏移下是否自阴影的元组（行优先）。

    输入为 ``_prepare_depth`` 产出的填充元组，可安全作为 LRU 缓存键；
    缓存让一万次重复判定保持廉价。9 个抽头手写展开以避免内层循环开销。
    """
    mask = []
    append = mask.append
    for r in range(height):
        above = padded[r]          # 填充后第 r 行即原图第 r-1 行
        row = padded[r + 1]
        below = padded[r + 2]
        for c in range(width):
            receiver = row[c + 1]
            append(
                above[c] + bias < receiver
                or above[c + 1] + bias < receiver
                or above[c + 2] + bias < receiver
                or row[c] + bias < receiver
                or row[c + 1] + bias < receiver
                or row[c + 2] + bias < receiver
                or below[c] + bias < receiver
                or below[c + 1] + bias < receiver
                or below[c + 2] + bias < receiver
            )
    return tuple(mask)


def _shadow_rate(padded, height, width, bias):
    """自阴影比例（无缓存，见 ``_DepthInfo.shadow_rate``）。"""
    mask = _shadow_mask(padded, height, width, bias)
    return sum(mask) / (height * width)


def _leak_rate(padded, height, width, bias):
    """漏光比例（无缓存，见 ``_DepthInfo.leak_rate``）。

    偏移非负，因此 ``tap + bias < receiver`` 成立时必有 ``tap < receiver``：
    施加偏移后被判定为自阴影的集合是零偏移集合的子集，漏光纹素数就是两者
    差集大小 ``sum(reference) - sum(biased)``。
    """
    reference = _shadow_mask(padded, height, width, 0.0)
    total = sum(reference)
    if total == 0:
        return 0.0
    biased = _shadow_mask(padded, height, width, bias)
    leaked = total - sum(biased)
    return leaked / total


class _DepthInfo:
    """校验并填充后的深度图，以及按偏移缓存的自阴影率/漏光率。

    ``padded`` 为四周边缘复制的不可变元组；``rates`` 与 ``leaks`` 是
    ``偏移 -> 比例`` 的小字典。缓存挂在对象上而不是以整张深度图作键，
    因此重复判定的查表代价与深度图大小无关。
    """

    __slots__ = ("height", "width", "padded", "rates", "leaks")

    _CACHE_LIMIT = 64

    def __init__(self, height, width, padded):
        self.height = height
        self.width = width
        self.padded = padded
        self.rates = {}
        self.leaks = {}

    def shadow_rate(self, bias):
        rates = self.rates
        if bias not in rates:
            if len(rates) >= self._CACHE_LIMIT:
                rates.clear()
            rates[bias] = _shadow_rate(
                self.padded, self.height, self.width, bias
            )
        return rates[bias]

    def leak_rate(self, bias):
        leaks = self.leaks
        if bias not in leaks:
            if len(leaks) >= self._CACHE_LIMIT:
                leaks.clear()
            leaks[bias] = _leak_rate(
                self.padded, self.height, self.width, bias
            )
        return leaks[bias]


class ShadowBias:
    """常量 + 斜率 + 法线偏移模型。"""

    __slots__ = ("_constant", "_slope", "_normal")

    def __init__(self, constant, slope, normal):
        """构造。

        ``constant``、``slope``、``normal`` 必须为有限非负实数。负值、
        NaN、无穷及非数值会抛出彼此可区分的 ``ShadowBiasError`` 子类
        （均为 ``ValueError``）。
        """
        self._constant = _non_negative(
            "constant", constant, InvalidConstantError
        )
        self._slope = _non_negative("slope", slope, InvalidSlopeError)
        self._normal = _non_negative(
            "normal", normal, InvalidNormalOffsetError
        )

    @property
    def constant(self):
        return self._constant

    @property
    def slope(self):
        return self._slope

    @property
    def normal(self):
        return self._normal

    def _depth_terms(self, normal, light):
        """返回 (tan_theta, normal_offset, cos_theta)。

        斜率偏移与表面斜率成正比：``tan(theta)`` 由归一化后的夹角直接
        计算，避免 ``acos`` 的额外舍入。法线偏移沿法线方向施加，其深度
        分量等于 ``normal`` 本身；按光源方向符号修正——表面朝向光源时取
        ``+normal``，背向或垂直（``N·L <= 0``）时取 0，以免把背光面推离
        光源而掩盖真实的遮挡。
        """
        nx, ny, nz = _unit_vector(normal, "normal")
        lx, ly, lz = _unit_vector(light, "light")
        cos_theta = nx * lx + ny * ly + nz * lz
        # 抵消归一化带来的舍入误差，保证 sqrt 定义域内。
        if cos_theta > 1.0:
            cos_theta = 1.0
        elif cos_theta < -1.0:
            cos_theta = -1.0
        if cos_theta > 0.0:
            sin_theta = math.sqrt(1.0 - cos_theta * cos_theta)
            tan_theta = sin_theta / cos_theta
            normal_offset = self._normal
        else:
            # 背向或垂直：表面不受光，斜率项与法线项按符号修正为 0。
            tan_theta = 0.0
            normal_offset = 0.0
        return tan_theta, normal_offset, cos_theta

    def bias(self, normal, light):
        """返回总深度偏移量（float，单位为光源空间深度单位）。

        ``normal`` 与 ``light`` 会自动归一化；二者必须为有限、非零的
        三维向量，否则抛出 ``InvalidVectorError``。斜率项严格等于
        ``slope * tan(theta)``，法线项在 ``N·L > 0`` 时严格等于
        ``normal``，否则为 0。
        """
        tan_theta, normal_offset, _ = self._depth_terms(normal, light)
        return float(
            self._constant
            + self._slope * tan_theta
            + normal_offset
        )

    def self_shadow_rate(self, depth, normal, light):
        """返回给定深度图上的自阴影率（0 到 1 的 float）。

        偏移足够大时 3x3 PCF 深度测试不再命中任何遮挡，结果严格为 0。
        输入深度图不会被修改。
        """
        info = _prepare_depth(depth)
        bias = self.bias(normal, light)
        return float(info.shadow_rate(bias))

    def peter_panning(self, depth, normal, light):
        """返回漏光比例（Peter-Panning，0 到 1 的 float）。

        定义为零偏移时被判定为自阴影、但在当前偏移下被误判为受光的纹素
        占零偏移自阴影纹素的比例。没有本应存在的自阴影时返回 0.0。
        """
        info = _prepare_depth(depth)
        bias = self.bias(normal, light)
        return float(info.leak_rate(bias))
