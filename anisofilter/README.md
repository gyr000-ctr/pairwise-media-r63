# anisofilter

## 题面（可直接粘贴）

各向异性过滤（椭圆加权 + LOD 偏置）。约束：采样足迹用屏幕空间导数构造椭圆，长短轴比与解析式 ≤1e-9；采样数按长短轴比自适应且有上限；加权核和为 1（≤1e-12）；各向同性时退化为双线性（≤1e-9）；LOD 偏置单调影响模糊度；10 万次采样不超过 500 ms；非法各向异性度可区分报错。 工作目录为仓库内的 anisofilter/。 验收：cd anisofilter && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd anisofilter && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
