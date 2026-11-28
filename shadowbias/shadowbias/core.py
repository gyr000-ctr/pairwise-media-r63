"""shadowbias 核心 API（初始未实现，仅标准库）。"""


class ShadowBias:
    def __init__(self, constant, slope, normal):
        """构造"""
        raise NotImplementedError

    def bias(self, normal, light):
        """偏移量"""
        raise NotImplementedError

    def self_shadow_rate(self, depth, normal, light):
        """自阴影率"""
        raise NotImplementedError
