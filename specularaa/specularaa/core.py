"""高光抗锯齿：基于法线方差的高光粗糙度补偿（仅使用标准库）。

核心定义
--------
* 法线方差：把法线网格看作像素图，对每一条水平/垂直相邻边取
  ``|n_a - n_b|^2``，再对所有边求平均后除以 2::

      var = sum_edges |n_a - n_b|^2 / (2 * E)

  因子 1/2 使该估计量对应单位法线分布的协方差迹
  （相邻样本 ``E|n_a-n_b|^2 = 2 * tr(C)``），因此对单位法线
  ``0 <= var <= 1``。只有一个像素（无邻边）时方差为 0。
* 粗糙度补偿：``alpha = min(1, sqrt(alpha0^2 + var))``；方差为 0
  时原样返回 ``alpha0``。
"""

import math

__all__ = [
    "SpecularAA",
    "SpecularAAError",
    "InvalidNormalError",
    "InvalidRoughnessError",
    "InvalidVarianceError",
]


class SpecularAAError(ValueError):
    """specularaa 参数错误的基类（仍然属于 ValueError）。"""


class InvalidNormalError(SpecularAAError):
    """法线网格非法（空、形状不一致、零向量、非有限值等）。"""


class InvalidRoughnessError(SpecularAAError):
    """粗糙度非法（非实数、非有限值或不在 [0, 1] 内）。"""


class InvalidVarianceError(SpecularAAError):
    """方差非法（非实数、非有限值或为负数）。"""


def _real(value, exc, what):
    """把 ``value`` 转成有限 float，否则抛出 ``exc``。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise exc("%s 必须是实数，得到 %s" % (what, type(value).__name__))
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        raise exc("%s 无法转换为浮点数" % what)
    if not math.isfinite(result):
        raise exc("%s 必须是有限值" % what)
    return result


def _normal(vec):
    """校验一个法线向量并转换为 float 三元组。"""
    if isinstance(vec, (str, bytes)):
        raise InvalidNormalError("法线必须是长度为 3 的数值序列")
    try:
        items = list(vec)
    except TypeError:
        raise InvalidNormalError("法线必须是长度为 3 的数值序列")
    if len(items) != 3:
        raise InvalidNormalError("法线必须是长度为 3 的数值序列，得到长度 %d" % len(items))
    out = tuple(_real(v, InvalidNormalError, "法线分量") for v in items)
    if out[0] == 0.0 and out[1] == 0.0 and out[2] == 0.0:
        raise InvalidNormalError("法线不能是零向量")
    return out


def _grid(normals):
    """校验法线网格，返回等宽的 float 三元组二维列表。"""
    if normals is None or isinstance(normals, (str, bytes)):
        raise InvalidNormalError("法线网格必须是二维数值序列")
    try:
        rows = list(normals)
    except TypeError:
        raise InvalidNormalError("法线网格必须是二维数值序列")
    if not rows:
        raise InvalidNormalError("法线网格不能为空")

    grid = []
    width = None
    for row in rows:
        if isinstance(row, (str, bytes)):
            raise InvalidNormalError("法线网格的每一行必须是数值序列")
        try:
            cells = list(row)
        except TypeError:
            raise InvalidNormalError("法线网格的每一行必须是数值序列")
        if not cells:
            raise InvalidNormalError("法线网格不能包含空行")
        if width is None:
            width = len(cells)
        elif len(cells) != width:
            raise InvalidNormalError("法线网格的每一行宽度必须一致")
        grid.append([_normal(cell) for cell in cells])
    return grid


class SpecularAA:
    """法线方差估计与高光粗糙度补偿。"""

    def variance(self, normals):
        """由四邻（水平/垂直）法线差分估计法线方差。"""
        return self._variance_grid(_grid(normals))

    @staticmethod
    def _variance_grid(grid):
        height = len(grid)
        width = len(grid[0])
        total = 0.0
        edges = 0

        # 水平边：每个像素与其右邻。
        for y in range(height):
            row = grid[y]
            for x in range(width - 1):
                ax, ay, az = row[x]
                bx, by, bz = row[x + 1]
                dx = ax - bx
                dy = ay - by
                dz = az - bz
                total += dx * dx + dy * dy + dz * dz
                edges += 1

        # 垂直边：每个像素与其下邻。
        for y in range(height - 1):
            row = grid[y]
            below = grid[y + 1]
            for x in range(width):
                ax, ay, az = row[x]
                bx, by, bz = below[x]
                dx = ax - bx
                dy = ay - by
                dz = az - bz
                total += dx * dx + dy * dy + dz * dz
                edges += 1

        if edges == 0:  # 单像素或无邻边
            return 0.0
        return float(total / (2.0 * edges))

    def filtered(self, roughness, var):
        """按方差加性补偿粗糙度：alpha = min(1, sqrt(alpha0^2 + var))。"""
        alpha0 = _real(roughness, InvalidRoughnessError, "粗糙度")
        if not 0.0 <= alpha0 <= 1.0:
            raise InvalidRoughnessError(
                "粗糙度必须在 [0, 1] 内，得到 %r" % alpha0
            )
        variance = _real(var, InvalidVarianceError, "方差")
        if variance < 0.0:
            raise InvalidVarianceError("方差必须非负，得到 %r" % variance)
        if variance == 0.0:
            return float(alpha0)
        return float(min(1.0, math.sqrt(alpha0 * alpha0 + variance)))

    def apply(self, normals, roughness):
        """对整幅法线图应用补偿，返回与法线网格同形状的粗糙度图。

        ``roughness`` 可以是标量（整幅图统一粗糙度），也可以是
        与 ``normals`` 同形状的二维序列，或长度为 ``h * w`` 的扁平序列。
        """
        grid = _grid(normals)
        height = len(grid)
        width = len(grid[0])
        variance = self._variance_grid(grid)

        if isinstance(roughness, bool) or isinstance(roughness, (int, float)):
            alpha0 = _real(roughness, InvalidRoughnessError, "粗糙度")
            if not 0.0 <= alpha0 <= 1.0:
                raise InvalidRoughnessError(
                    "粗糙度必须在 [0, 1] 内，得到 %r" % alpha0
                )
            roughness_map = [[alpha0] * width for _ in range(height)]
        else:
            roughness_map = self._roughness_map(roughness, height, width)

        return [
            [self.filtered(alpha0, variance) for alpha0 in row]
            for row in roughness_map
        ]

    @staticmethod
    def _roughness_map(roughness, height, width):
        if isinstance(roughness, (str, bytes)):
            raise InvalidRoughnessError("粗糙度必须是标量或二维数值序列")
        try:
            rows = list(roughness)
        except TypeError:
            raise InvalidRoughnessError("粗糙度必须是标量或二维数值序列")
        if not rows:
            raise InvalidRoughnessError("粗糙度图不能为空")

        # 扁平序列：长度为 height * width。
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in rows):
            if len(rows) != height * width:
                raise InvalidRoughnessError(
                    "扁平粗糙度序列长度应为 %d，得到 %d"
                    % (height * width, len(rows))
                )
            values = [
                _real(v, InvalidRoughnessError, "粗糙度") for v in rows
            ]
            for v in values:
                if not 0.0 <= v <= 1.0:
                    raise InvalidRoughnessError(
                        "粗糙度必须在 [0, 1] 内，得到 %r" % v
                    )
            return [
                values[y * width:(y + 1) * width] for y in range(height)
            ]

        # 二维序列：形状需与法线网格一致。
        if len(rows) != height:
            raise InvalidRoughnessError(
                "粗糙度图高度应为 %d，得到 %d" % (height, len(rows))
            )
        result = []
        for row in rows:
            if isinstance(row, (str, bytes)):
                raise InvalidRoughnessError("粗糙度图的每一行必须是数值序列")
            try:
                cells = list(row)
            except TypeError:
                raise InvalidRoughnessError("粗糙度图的每一行必须是数值序列")
            if len(cells) != width:
                raise InvalidRoughnessError(
                    "粗糙度图宽度应为 %d，得到 %d" % (width, len(cells))
                )
            values = []
            for cell in cells:
                v = _real(cell, InvalidRoughnessError, "粗糙度")
                if not 0.0 <= v <= 1.0:
                    raise InvalidRoughnessError(
                        "粗糙度必须在 [0, 1] 内，得到 %r" % v
                    )
                values.append(v)
            result.append(values)
        return result
