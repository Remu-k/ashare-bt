"""Example 02: Quantify the phantom alpha of naive backtesting vs realistic A-share rules.

Outputs a 1080p comparison chart (output/ab_realistic_vs_naive.png) ready for videos/articles.
Disclaimer: Synthetic educational example only; not investment advice.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ashare_bt import BacktestConfig, BacktestEngine, generate_sample_market


def build_high_turnover_reversal(bars: pd.DataFrame, top_n: int = 8, step: int = 5) -> pd.DataFrame:
    df = bars.sort_values(["code", "date"]).copy()
    df["sig"] = -df.groupby("code")["close"].pct_change(5)
    dates = sorted(df["date"].unique())[10::step]
    rows = []
    for d in dates:
        top = df[df["date"] == d].dropna(subset=["sig"]).nlargest(top_n, "sig")
        if top.empty:
            continue
        w = 1.0 / len(top)
        for code in top["code"]:
            rows.append({"date": d, "code": code, "weight": w})
    return pd.DataFrame(rows)


def main(save_chart: bool = True) -> dict:
    bars, benchmark = generate_sample_market(n_stocks=40, n_days=500, seed=42)
    target_weights = build_high_turnover_reversal(bars, top_n=8, step=5)

    res_naive = BacktestEngine(target_weights, bars, BacktestConfig.naive()).run()
    res_real = BacktestEngine(target_weights, bars, BacktestConfig.realistic()).run()

    s_naive = res_naive.summary(benchmark)
    s_real = res_real.summary(benchmark)

    print("=== A/B Comparison: Naive vs Realistic A-Share Backtest ===")
    print(
        f"Naive     | AnnRet={s_naive['annual_return']:+.2%} | Sharpe={s_naive['sharpe_ratio']:+.2f} "
        f"| MDD={s_naive['max_drawdown']:.2%}"
    )
    print(
        f"Realistic | AnnRet={s_real['annual_return']:+.2%} | Sharpe={s_real['sharpe_ratio']:+.2f} "
        f"| MDD={s_real['max_drawdown']:.2%} | Rejs={s_real['rejection_breakdown']}"
    )
    print(f"Phantom Alpha Gap: {(s_naive['annual_return'] - s_real['annual_return']):+.2%}/yr")

    if save_chart:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False

        out_dir = Path(__file__).resolve().parent.parent / "output"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "ab_realistic_vs_naive.png"

        fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=150)
        (res_naive.nav / res_naive.nav.iloc[0]).plot(
            ax=ax,
            label=f"理想回测（同日收盘成交/无约束/零成本） 年化 {s_naive['annual_return']:+.1%}",
            linewidth=2.2,
            color="#e74c3c",
            linestyle="--",
        )
        (res_real.nav / res_real.nav.iloc[0]).plot(
            ax=ax,
            label=f"真实规则（次日开盘/T+1/涨跌停/双边成本） 年化 {s_real['annual_return']:+.1%}",
            linewidth=2.4,
            color="#1f77b4",
        )
        (benchmark / benchmark.iloc[0]).plot(
            ax=ax, label="市场基准（合成）", linewidth=1.4, color="#7f8c8d", alpha=0.8
        )
        ax.set_title("为什么你的回测年化好看、实盘却亏钱？（A 股交易约束 A/B 实测）", fontsize=15, pad=14)
        ax.set_ylabel("累计净值（起点 = 1.0）", fontsize=12)
        ax.set_xlabel("交易日期", fontsize=12)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper left", fontsize=10.5)
        fig.text(
            0.99,
            0.01,
            "ashare-bt 演示脚本 · 合成数据仅供方法学习，不构成投资建议",
            ha="right",
            fontsize=9,
            color="#666666",
        )
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)
        print(f"Saved chart: {out_path}")

    return {"naive": s_naive, "realistic": s_real}


if __name__ == "__main__":
    main()
