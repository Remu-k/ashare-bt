"""Example 01: End-to-end 5-minute quickstart (factor -> HAC test -> realistic backtest)."""

from __future__ import annotations

import pandas as pd

from ashare_bt import (
    BacktestConfig,
    BacktestEngine,
    FactorTester,
    generate_sample_market,
    preprocess_factor,
)


def main() -> None:
    # 1. Generate synthetic A-share market data (works 100% offline)
    bars, benchmark = generate_sample_market(n_stocks=40, n_days=500, seed=42)

    # 2. Construct a 20-day short-term reversal factor & 20-day forward returns
    df = bars.sort_values(["code", "date"]).copy()
    df["value"] = -df.groupby("code")["close"].pct_change(20)
    df["fwd_ret"] = df.groupby("code")["close"].pct_change(20).shift(-20)

    factor_raw = df[["date", "code", "value"]].dropna()
    fwd_ret = df[["date", "code", "fwd_ret"]].dropna()
    size = df[["date", "code", "total_mv"]]
    industry = df[["date", "code", "industry"]]

    # 3. Cross-sectional preprocessing (MAD -> Z-Score -> size/industry neutralize -> Z-Score)
    factor_clean = preprocess_factor(factor_raw, size=size, industry=industry)

    # 4. Triple-evidence factor test (RankIC + Newey-West HAC + Quintiles + Fama-MacBeth)
    tester = FactorTester(factor_clean, fwd_ret)
    report = tester.full_report(n_groups=5)
    print("=== Factor Validation (Reversal 20D) ===")
    print(f"RankIC mean       : {report['ic']['RankIC_mean']:.4f}")
    print(f"ICIR (traditional): {report['ic']['ICIR_traditional']:.4f}")
    print(f"ICIR (HAC)        : {report['ic']['ICIR_HAC']:.4f}")
    print(f"HAC t-stat        : {report['ic']['t_stat_HAC']:.2f} (lags={report['ic']['hac_maxlags']})")
    print(f"Fama-MacBeth t    : {report['fama_macbeth']['t_stat']:.2f}")
    print(f"Long-Short mean   : {report['long_short_return']:.4%}")

    # 5. Build Top-10 equal-weight portfolio rebalanced every 20 trading days
    rebal_dates = sorted(factor_clean["date"].unique())[::20]
    weight_rows = []
    for d in rebal_dates:
        top = factor_clean[factor_clean["date"] == d].nlargest(10, "value")
        w = 1.0 / len(top)
        for code in top["code"]:
            weight_rows.append({"date": d, "code": code, "weight": w})
    target_weights = pd.DataFrame(weight_rows)

    # 6. Run realistic A-share backtest
    res = BacktestEngine(target_weights, bars, BacktestConfig.realistic()).run()
    s = res.summary(benchmark_nav=benchmark)
    print("\n=== Realistic A-Share Backtest Summary ===")
    print(f"Annual Return  : {s['annual_return']:.2%}")
    print(f"Sharpe Ratio   : {s['sharpe_ratio']:.2f}")
    print(f"Max Drawdown   : {s['max_drawdown']:.2%}")
    print(f"Annual Turnover: {s['annual_turnover']:.2f}x")
    print(f"Trades / Rejs  : {s['trade_count']} / {s['rejection_count']} {s['rejection_breakdown']}")


if __name__ == "__main__":
    main()
