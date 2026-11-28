# shadowbias

## 题面（可直接粘贴）

阴影偏移（斜率偏移 + 法线偏移）。约束：斜率偏移与表面斜率成正比且与解析式 ≤1e-12；法线偏移沿法线投影并按光源方向符号修正；自阴影率在给定深度图上可测且必为 0（偏移足够时）；偏移过大会产生漏光（peter-panning），必须报告该量；1 万次判定不超过 300 ms；非法偏移可区分报错。 工作目录为仓库内的 shadowbias/。 验收：cd shadowbias && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd shadowbias && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
