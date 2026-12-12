# ashare-bt

[![CI](https://github.com/Remu-k/ashare-bt/actions/workflows/ci.yml/badge.svg)](https://github.com/Remu-k/ashare-bt/actions/workflows/ci.yml)
[![Python 3.11–3.13](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Honest, look-ahead-free backtesting for China A-shares.** · [中文 README](README.md)

`ashare-bt` is a lightweight, pure-Python, zero-database event-driven backtest engine and factor testing toolkit built specifically to eliminate the most common sources of inflated paper alpha in A-share quant research:

- **Strict anti-look-ahead execution**: signals generated at day `d` close default to executing at day `d + 1` open (`execution_timing="next_open"`).
- **Date-aware China A-share rules**:
  - Board-aware price limits: Main Board ±10%, Main ST ±5%, ChiNext (±10% before 2020-08-24 reform, ±20% on/after), STAR ±20%, BSE ±30%, plus IPO-window and delisting-first-day exemptions;
  - T+1 share freeze, limit-up buy rejection, limit-down sell rejection, suspension carry-forward valuation;
  - Board lot sizes: Main/ChiNext 100-share multiples, STAR 200+1, BSE 100+1, with odd-lot liquidation allowed on sells;
  - Date-aware bilateral costs: commission + slippage + sell-side stamp duty cutover (0.10% → 0.05% on 2023-08-28).
- **Multi-factor combination & Point-in-Time alignment**: equal / rolling RankIC / regularized Max-ICIR weights with mandatory `horizon + 1` shift to prevent forward-return leakage, Top-N capped portfolio construction, and `align_pit_financial()` (`pit` vs naive `report_date`).
- **Rigorous statistical validation**: MAD winsorize → Z-Score → size/industry OLS neutralization, RankIC with **Newey-West HAC** autocorrelation-adjusted ICIR/t-stats, stratified quintiles, Fama-MacBeth regression, and Bailey & López de Prado **Deflated Sharpe Ratio**.
- **Built-in CLI & zero DB setup**: local Parquet/CSV cache + `ashare-bt selftest`, `ashare-bt demo`, and `ashare-bt config-tushare`.

> **Disclaimer**: For quantitative engineering education and research methodology only. Not investment advice. Does not bundle or redistribute market data—bring your own AKShare or Tushare access.

---

## Quantifying Phantom Alpha

![Naive vs Realistic A-Share Backtest](docs/assets/ab_realistic_vs_naive.png)

![Multiple Testing & Deflated Sharpe Ratio](docs/assets/deflated_sharpe_trap.png)

---

## Installation & Quickstart

```bash
pip install -e .
pip install -e ".[all]"      # matplotlib, pyarrow, akshare, tushare

ashare-bt selftest           # check Python, OpenSSL, non-ASCII path I/O, and engine
ashare-bt demo               # 5-second offline A/B comparison demo
ashare-bt config-tushare     # safely store TUSHARE_TOKEN into .env (masked input)
```

Tested on Python 3.11 – 3.13 across **Windows, macOS, and Linux** (including non-ASCII paths).

```python
from ashare_bt import (
    BacktestConfig,
    BacktestEngine,
    build_top_n_weights,
    generate_sample_market,
    plot_ab_comparison,
)

bars, benchmark = generate_sample_market(n_stocks=40, n_days=400, seed=42)
df = bars.sort_values(["code", "date"]).copy()
df["score"] = -df.groupby("code")["close"].pct_change(5)
weights = build_top_n_weights(df[["date", "code", "score"]].dropna(), top_n=8, freq="W", max_weight=0.20)

res_naive = BacktestEngine(weights, bars, BacktestConfig.naive()).run()
res_real = BacktestEngine(weights, bars, BacktestConfig.realistic()).run()
print("Phantom Alpha Gap:", f"{res_naive.summary(benchmark)['annual_return'] - res_real.summary(benchmark)['annual_return']:+.2%}/yr")
plot_ab_comparison(res_naive, res_real, benchmark, save_path="output/ab.png")
```

---

## Interactive Notebooks

- [`notebooks/01_quickstart_hs300_momentum.ipynb`](notebooks/01_quickstart_hs300_momentum.ipynb) — End-to-end factor preprocessing, HAC validation, multi-factor combination, and realistic backtesting
- [`notebooks/02_t1_limit_up_down_ab.ipynb`](notebooks/02_t1_limit_up_down_ab.ipynb) — Layer-by-layer decomposition of look-ahead, T+1/limit constraints, and transaction costs
- [`notebooks/03_survivorship_and_pit_bias.ipynb`](notebooks/03_survivorship_and_pit_bias.ipynb) — Quantifying survivorship bias, financial report-date look-ahead vs PIT, and Deflated Sharpe Ratio

## License

[MIT License](LICENSE)
