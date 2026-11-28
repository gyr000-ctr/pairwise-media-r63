"""anisofilter 核心 API（初始未实现，仅标准库）。"""


class AnisoFilter:
    def __init__(self, max_aniso, samples):
        """构造"""
        raise NotImplementedError

    def footprint(self, dudx, dvdy):
        """椭圆轴"""
        raise NotImplementedError

    def weights(self, ratio):
        """采样权重"""
        raise NotImplementedError
