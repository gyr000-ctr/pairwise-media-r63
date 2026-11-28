# mipgen

## 题面（可直接粘贴）

Mip 链生成（非 2 的幂 + 带限滤波 + 级选择）。约束：每级为上一级 2x2 面积平均，与逐像素参考一致（≤1e-12）；在线性空间求平均后回转 sRGB，往返 ≤1e-6；必须支持非 2 的幂与奇数尺寸（边界按复制裁剪，级数 = floor(log2(max(w,h)))+1）；滤波核在 Kaiser 与 box 两种模式下都可选，Kaiser 模式的高频泄漏比 box 低 ≥3 dB（可测）；必须按屏幕空间导数给出三线性级选择权重且权重和为 1（≤1e-12）；总能量与 0 级平均一致（≤1e-9）；10 万像素不超过 600 ms；非法图像可区分报错。 工作目录为仓库内的 mipgen/。 验收：cd mipgen && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd mipgen && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
