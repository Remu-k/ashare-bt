# ashare-bt 文档

**不做自欺欺人的 A 股回测。**

`ashare-bt` 是一个面向 A 股量化研究与工程教学的纯 Python 事件驱动回测引擎和因子检验工具包。

## 核心设计原则

1. **默认严谨，偏误显式可控**：默认配置 `BacktestConfig.realistic()` 强制启用次日开盘撮合、T+1、板块日期化涨跌停、整手与双边交易成本；仅当您需要量化偏误大小时，才使用 `BacktestConfig.naive()` 进行同口径 A/B 对比。
2. **零全局状态、零数据库依赖**：所有参数通过 `BacktestConfig` / `CostConfig` / `RuleConfig` 显式传入，行情支持本地 Parquet/CSV 缓存与离线合成面板。
3. **可审计账本**：回测输出 `nav`、`trades`、`rejections`（逐笔拒单原因）与 `daily_state` 四张完整账本。

## 5 分钟快速开始

```bash
pip install -e ".[all]"
ashare-bt selftest
ashare-bt demo
```

> **免责声明**：本工具仅供量化方法学习与研究使用，不构成任何证券投资建议，不附带行情数据。
