# ashare-bt

[![CI](https://github.com/Remu-k/ashare-bt/actions/workflows/ci.yml/badge.svg)](https://github.com/Remu-k/ashare-bt/actions/workflows/ci.yml)
[![Python 3.11–3.13](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**不做自欺欺人的 A 股回测。** · [English README](README_EN.md)

`ashare-bt` 是一个轻量、纯 Python、零数据库依赖的 A 股事件驱动回测引擎与因子检验工具包。专为消除常见回测"虚高幻觉"而设计：

- **强制防前视撮合**：信号日 `d` 收盘生成目标持仓，默认在下一交易日 `d+1` 开盘价撮合，杜绝"收盘出信号、收盘直接成交"的偷看未来偏差。
- **日期化 A 股交易规则**：
  - 板块涨跌停：主板 ±10%、主板 ST ±5%、创业板（2020-08-24 注册制改革前 ±10%，改革后 ±20%）、科创板 ±20%、北交所 ±30%、新股前 5 日与退市整理首日无涨跌幅限制；
  - T+1 冻结份额、涨停拒买、跌停拒卖、停牌拒单并沿用最近收盘价估值；
  - 申报单位：主板/创业板 100 股整数倍、科创板 200 股起 1 股递增、北交所 100 股起 1 股递增，卖出允许零股清仓；
  - 日期化双边成本：佣金 + 滑点 + 卖出印花税（2023-08-28 起自动由 0.1% 减半至 0.05%）。
- **防前视多因子合成与 PIT 对齐**：内置等权 / 历史 RankIC / Max-ICIR 合成（强制 `horizon + 1` 滞后移位防未来收益泄漏）、Top-N 权重上限截断与小市值/ST 过滤，以及 `align_pit_financial()`（对比公告日 PIT 对齐与报告期前视对齐）。
- **统计严谨的因子检验**：MAD 去极值 → Z-Score → 市值/行业中性化、RankIC + **Newey-West HAC** 自相关调整 ICIR、五分组单调性、Fama-MacBeth 回归、**Deflated Sharpe Ratio**（控制多重试错偏差）。
- **一键自检与零数据库门槛**：本地 Parquet/CSV 缓存 + `ashare-bt selftest` 环境体检（覆盖 Windows 中文路径 / OpenSSL / 引擎冒烟），安装后 5 分钟内跑出第一张 1080p 回测图。

> **免责与合规声明**：本项目仅供量化工程学习与方法研究使用，不构成任何证券投资建议，不提供任何选股信号或收益承诺，也不附带任何真实行情数据（接入 AKShare 或 Tushare 时请使用您本人的合法访问方式与 Token）。

---

## 一眼看清"回测水分"

### 1. 同策略 A/B 对比：理想回测 vs 真实 A 股规则

![理想回测与真实 A 股规则对比](docs/assets/ab_realistic_vs_naive.png)

### 2. 多重试错陷阱：调参 N 次后的表观夏普 vs Deflated Sharpe 有效概率

![Deflated Sharpe 检验多重试错](docs/assets/deflated_sharpe_trap.png)

---

## 快速安装与 5 秒体验

```bash
pip install -e .
# 如需 1080p 绘图、Parquet 缓存与 AKShare / Tushare 数据源：
pip install -e ".[all]"

# 1. 一键环境自检（检查 Python / OpenSSL / 中文路径 I/O / 引擎冒烟）
ashare-bt selftest

# 2. 5 秒离线体验（自动输出理想 vs 真实 A/B 对比指标与图表）
ashare-bt demo

# 3. 安全配置您自己的 Tushare Token（隐藏输入，写入 .env，不回显）
ashare-bt config-tushare
```

支持 Python 3.11 – 3.13，CI 持续覆盖 **Windows / macOS / Linux** 与 **中文路径**。

---

## 5 分钟核心代码示例

```python
import pandas as pd
from ashare_bt import (
    BacktestConfig,
    BacktestEngine,
    build_top_n_weights,
    generate_sample_market,
    plot_ab_comparison,
)

# 1. 生成离线合成 A 股行情（含主板/创业板/科创板/ST/涨跌停/停牌）
bars, benchmark = generate_sample_market(n_stocks=40, n_days=400, seed=42)

# 2. 构造 5 日反转信号，周频等权 Top-8，单票上限 20%
df = bars.sort_values(["code", "date"]).copy()
df["score"] = -df.groupby("code")["close"].pct_change(5)
target_weights = build_top_n_weights(
    df[["date", "code", "score"]].dropna(), top_n=8, freq="W", max_weight=0.20
)

# 3. 同口径 A/B 对比：理想回测 vs 真实 A 股规则回测
res_naive = BacktestEngine(target_weights, bars, BacktestConfig.naive()).run()
res_real = BacktestEngine(target_weights, bars, BacktestConfig.realistic()).run()

print("理想回测年化:", f"{res_naive.summary(benchmark)['annual_return']:+.2%}")
print("真实规则年化:", f"{res_real.summary(benchmark)['annual_return']:+.2%}")
print("拒单明细:", res_real.summary(benchmark)["rejection_breakdown"])

# 4. 一行导出 1080p 对比图（需安装 ashare-bt[viz]）
plot_ab_comparison(res_naive, res_real, benchmark, save_path="output/ab.png")
```

---

## 示例 Notebook 与脚本

### Jupyter Notebooks（`notebooks/`）

| Notebook | 核心内容 |
|---|---|
| [`01_quickstart_hs300_momentum.ipynb`](notebooks/01_quickstart_hs300_momentum.ipynb) | 多因子预处理 → HAC / 五分组 / Fama-MacBeth → `horizon+1` IC 合成 → 真实回测与绘图 |
| [`02_t1_limit_up_down_ab.ipynb`](notebooks/02_t1_limit_up_down_ab.ipynb) | 逐层拆解回测水分：前视成交 → T+1/涨跌停/整手 → 佣金/滑点/印花税 |
| [`03_survivorship_and_pit_bias.ipynb`](notebooks/03_survivorship_and_pit_bias.ipynb) | 三大隐形偏差量化实测：幸存者偏差、财报公告日 PIT 前视偏差、Deflated Sharpe |

### 命令行脚本（`examples/`）

```bash
python examples/01_quickstart_momentum.py
python examples/02_ab_realistic_vs_naive.py
python examples/03_deflated_sharpe_trap.py
```

---

## 接入真实行情数据（不附带任何内置数据）

```python
from ashare_bt import load_akshare_daily, load_tushare_daily

# 方式一：AKShare（免 Token）
bars = load_akshare_daily(["600519.SH", "000001.SZ"], "2023-01-01", "2025-12-31", cache_dir="data_cache")

# 方式二：Tushare Pro（通过环境变量 TUSHARE_TOKEN 提供您自己的令牌）
bars = load_tushare_daily(["600519.SH", "000001.SZ"], "2023-01-01", "2025-12-31", cache_dir="data_cache")
```

---

## 文档与测试

```bash
pytest -v
# 本地预览文档站（需安装 ashare-bt[docs]）：
mkdocs serve
```

详见 `docs/` 目录与 [`CHANGELOG.md`](CHANGELOG.md)。

## 开源协议

[MIT License](LICENSE)
