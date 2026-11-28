"""mipgen 核心 API（初始未实现，仅标准库）。"""


class MipGen:
    def build(self, image):
        """mip 链"""
        raise NotImplementedError

    def levels(self, w, h):
        """级数"""
        raise NotImplementedError

    def to_linear(self, v):
        """线性化"""
        raise NotImplementedError
