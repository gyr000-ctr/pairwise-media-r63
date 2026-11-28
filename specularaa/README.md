# specularaa

## 题面（可直接粘贴）

高光抗锯齿（法线方差滤波）。约束：法线方差由像素四邻法线差分估计且与解析式 ≤1e-9；粗糙度按方差加性补偿（alpha = sqrt(alpha0^2 + var)）且补偿后不大于 1；滤波后高光峰值不升高（单调）；方差为 0 时退化为原始粗糙度（≤1e-12）；1 万像素不超过 300 ms；非法粗糙度可区分报错。 工作目录为仓库内的 specularaa/。 验收：cd specularaa && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd specularaa && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
