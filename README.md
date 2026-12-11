# ashare-bt

**不做自欺欺人的 A 股回测。**

`ashare-bt` 是一个轻量、纯 Python、无数据库依赖的 A 股事件驱动回测引擎与因子检验工具包。专为消除常见回测"虚高幻觉"而设计：

- **强制防前视撮合**：信号日 `d` 收盘生成目标持仓，默认在下一交易日 `d+1` 开盘价撮合，杜绝"收盘出信号、收盘直接成交"的偷看未来偏差。
- **日期化 A 股交易规则**：
  - 板块涨跌停：主板 ±10%、主板 ST ±5%、创业板（2020-08-24 注册制改革前 ±10%，改革后 ±20%）、科创板 ±20%、北交所 ±30%、新股前 5 日与退市整理首日无涨跌幅限制；
  - T+1 冻结份额、涨停拒买、跌停拒卖、停牌拒单并沿用最近收盘价估值；
  - 申报单位：主板/创业板 100 股整数倍、科创板 200 股起 1 股递增、北交所 100 股起 1 股递增，卖出允许零股清仓；
  - 日期化双边成本：佣金 + 滑点 + 卖出印花税（2023-08-28 起自动由 0.1% 减半至 0.05%）。
- **可审计账本**：完整记录每一笔成交（`trades`）、每一笔拒单及原因（`rejections`）与逐日资金持仓快照（`daily_state`）。
- **一键 A/B 偏误对比**：内置 `BacktestConfig.realistic()` 与 `BacktestConfig.naive()`，两行代码直观量化"理想回测 vs 真实规则"之间的水分。
- **统计严谨的因子检验**：MAD 去极值 → Z-Score → 市值/行业中性化、RankIC + **Newey-West HAC** 自相关调整 ICIR、五分组单调性、Fama-MacBeth 回归、**Deflated Sharpe Ratio**（控制多重试错偏差）。
- **零数据库门槛**：本地 Parquet/CSV 缓存，自带离线合成市场数据生成器，安装后 5 分钟内跑出第一张回测净值图。

> **免责与合规声明**：本项目仅供量化工程学习与方法研究使用，不构成任何证券投资建议，不提供任何选股信号或收益承诺，也不附带任何真实行情数据（接入 AKShare 或 Tushare 时请使用您本人的合法访问方式与 Token）。

---

## 快速安装

```bash
pip install -e .
# 如需绘图与数据源扩展：
pip install -e ".[viz,akshare,tushare,parquet]"
```

支持 Python 3.11 – 3.13，兼容 Windows / macOS / Linux。

---

## 5 分钟上手

```python
import pandas as pd
from ashare_bt import BacktestConfig, BacktestEngine, generate_sample_market

# 1. 生成离线合成 A 股行情（含主板/创业板/科创板/ST/涨跌停/停牌）
bars, benchmark = generate_sample_market(n_stocks=40, n_days=400, seed=42)

# 2. 构造一个 20 日反转信号，每 20 个交易日等权选取 Top-10
df = bars.sort_values(["code", "date"]).copy()
df["rev_20d"] = -df.groupby("code")["close"].pct_change(20)
rebal_dates = sorted(df["date"].unique())[25::20]

weights = []
for d in rebal_dates:
    cross = df[df["date"] == d].dropna(subset=["rev_20d"]).nlargest(10, "rev_20d")
    for code in cross["code"]:
        weights.append({"date": d, "code": code, "weight": 1.0 / len(cross)})
target_weights = pd.DataFrame(weights)

# 3. 同口径对比：理想回测 vs 真实 A 股规则回测
res_naive = BacktestEngine(target_weights, bars, BacktestConfig.naive()).run()
res_real = BacktestEngine(target_weights, bars, BacktestConfig.realistic()).run()

print("理想回测（无成本/收盘成交/无约束）:", res_naive.summary(benchmark)["annual_return"])
print("真实规则（T+1/涨跌停/双边成本）:", res_real.summary(benchmark)["annual_return"])
print("拒单统计:", res_real.summary(benchmark)["rejection_breakdown"])
```

---

## 内置示例脚本（含 1080p 图表导出）

```bash
python examples/01_quickstart_momentum.py
python examples/02_ab_realistic_vs_naive.py
python examples/03_deflated_sharpe_trap.py
```

| 脚本 | 演示主题 |
|---|---|
| `examples/01_quickstart_momentum.py` | 完整流程：因子预处理 → Newey-West HAC 检验 → 真实回测 → 绩效摘要 |
| `examples/02_ab_realistic_vs_naive.py` | 为什么回测好看、实盘亏钱？直观对比前视成交与交易约束的水分（输出 PNG） |
| `examples/03_deflated_sharpe_trap.py` | 调参 100 次后的夏普还剩多少？Deflated Sharpe Ratio 实测（输出 PNG） |

---

## 接入真实行情数据

```python
from ashare_bt import load_akshare_daily, load_tushare_daily

# 方式一：AKShare（免费，无需 Token）
bars = load_akshare_daily(["600519.SH", "000001.SZ"], "2023-01-01", "2025-12-31", cache_dir="data_cache")

# 方式二：Tushare Pro（通过环境变量 TUSHARE_TOKEN 提供您自己的令牌）
bars = load_tushare_daily(["600519.SH", "000001.SZ"], "2023-01-01", "2025-12-31", cache_dir="data_cache")
```

---

## 运行测试

```bash
pytest
```

## 开源协议

[MIT License](LICENSE)
