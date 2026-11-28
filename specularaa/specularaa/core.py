"""specularaa 核心 API（初始未实现，仅标准库）。"""


class SpecularAA:
    def variance(self, normals):
        """法线方差"""
        raise NotImplementedError

    def filtered(self, roughness, var):
        """补偿后粗糙度"""
        raise NotImplementedError

    def apply(self, normals, roughness):
        """整图"""
        raise NotImplementedError
