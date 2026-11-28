"""aomap 核心 API：半球采样 + 余弦加权环境光遮蔽（仅使用 Python 标准库）。

模型
----
在表面法线指向的上半球做均匀方向采样，并以余弦项显式加权。
对极角余弦 z=cos(theta) 做分层抽样（方差缩减，估计仍无偏）：

    对第 i 个样本（i = 0..N-1）：
        u1 = (i + jitter_i) / N,  jitter_i ~ U(0, 1)
        u2 ~ U(0, 1)
        z = cos(theta) = u1, phi = 2*pi*u2
        w = (sin(theta)*cos(phi), sin(theta)*sin(phi), z)

遮蔽率即余弦加权可见性积分

    AO = (1/pi) * integral_H cos(theta) * V(w) d omega
       = sum_i weight_i * V(w_i),   weight_i = cos(theta_i) / sum_j cos(theta_j)

（均匀半球方向密度 1/(2*pi)，归一化余弦权重恰好消去常数因子，
权重和严格为 1。）遮蔽物以方位角扇区上的“地平线高度”给出：
采样方向的仰角正弦 sin(theta) 低于所在扇区遮蔽物高度时被遮挡。
均匀遮蔽物高度 h 的解析结果为 AO = 1 - h^2（全开敞 h=0 -> 1，
全封闭 h=1 -> 0）。
"""

import math
import random


class AoMap:
    def __init__(self, samples, seed):
        """构造余弦加权半球采样器。

        参数
        ----
        samples: 正整数，半球采样方向数。
        seed: 非负整数，随机数种子，保证结果可复现。
        """
        if isinstance(samples, bool) or not isinstance(samples, int):
            raise ValueError("samples 必须为正整数")
        if samples <= 0:
            raise ValueError("samples 必须为正整数")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed 必须为非负整数")
        if seed < 0:
            raise ValueError("seed 必须为非负整数")

        self.samples = samples
        self.seed = seed

        # 固定基准方向的均匀半球采样（确定性，由 seed 决定）；
        # 对 z=cos(theta) 分层以降低估计方差，方位角仍随机
        rng = random.Random(seed)
        directions = []
        for i in range(samples):
            u1 = (i + rng.random()) / samples
            u2 = rng.random()
            z = u1  # cos(theta)：分层均匀半球采样 z 落在第 i 个层内
            r = math.sqrt(max(0.0, 1.0 - z * z))  # sin(theta)
            phi = 2.0 * math.pi * u2
            directions.append((r * math.cos(phi), r * math.sin(phi), z))
        self._directions = directions

        # 余弦权重 weight_i = cos(theta_i) / sum_j cos(theta_j)，和为 1
        raw = [max(0.0, d[2]) for d in directions]
        total = math.fsum(raw)
        if not (total > 0.0):
            raise ValueError("采样退化：余弦权重之和非正")
        weights = [w / total for w in raw]
        # 数值补偿，保证 fsum(weights) 严格等于 1.0
        weights[-1] += 1.0 - math.fsum(weights)
        self._weights = weights

    def weights(self):
        """返回每个样本的余弦权重（list，权重和严格为 1）。"""
        return list(self._weights)

    @staticmethod
    def _validate_heights(heights):
        if not isinstance(heights, (list, tuple)):
            raise ValueError("heights 必须为非空数值序列")
        if len(heights) == 0:
            raise ValueError("heights 不能为空")
        hs = []
        for h in heights:
            if isinstance(h, bool) or not isinstance(h, (int, float)):
                raise ValueError("heights 的元素必须为数值")
            hf = float(h)
            if math.isnan(hf) or math.isinf(hf):
                raise ValueError("heights 的元素必须为有限数值")
            hs.append(hf)
        return hs

    def _visibility(self, heights):
        """计算每个采样方向的可见性指标（1 可见 / 0 被遮挡）。"""
        n = len(heights)
        vis = []
        for x, y, z in self._directions:
            # 方位角 -> 最近的遮蔽物扇区
            sector = int(math.floor((math.atan2(y, x) + math.pi)
                                    * n / (2.0 * math.pi)))
            if sector >= n:
                sector = n - 1
            horizon = math.sqrt(max(0.0, 1.0 - z * z))  # sin(theta)
            # 遮蔽物达到或越过光线仰角即遮挡；h=0 恒可见、h=1 恒遮挡
            vis.append(0.0 if heights[sector] > horizon else 1.0)
        return vis

    def occlusion(self, heights):
        """余弦加权可见性积分；1.0 表示全开敞，0.0 表示全封闭。"""
        hs = self._validate_heights(heights)
        vis = self._visibility(hs)
        return float(math.fsum(w * v for w, v in zip(self._weights, vis)))

    def variance(self, heights):
        """遮蔽率估计量的方差 Var(mean) = E[(V-E[V])^2] / N。

        随采样数 N 增大按 1/N 量级下降。
        """
        hs = self._validate_heights(heights)
        vis = self._visibility(hs)
        mean = math.fsum(w * v for w, v in zip(self._weights, vis))
        pop_var = math.fsum(w * (v - mean) * (v - mean)
                            for w, v in zip(self._weights, vis))
        return float(max(0.0, pop_var) / self.samples)
