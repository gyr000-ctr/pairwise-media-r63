"""aomap 核心 API（初始未实现，仅标准库）。"""


class AoMap:
    def __init__(self, samples, seed):
        """构造"""
        raise NotImplementedError

    def weights(self):
        """余弦权重"""
        raise NotImplementedError

    def occlusion(self, heights):
        """遮蔽率"""
        raise NotImplementedError
