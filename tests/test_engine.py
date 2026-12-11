"""Unit tests for the look-ahead-free event-driven BacktestEngine."""

from __future__ import annotations

import pandas as pd
import pytest

from ashare_bt import BacktestConfig, BacktestEngine, CostConfig, RuleConfig, generate_sample_market


def _bars_from_rows(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["date", "code", "open", "close", "pre_close"])


def test_next_open_execution_eliminates_lookahead():
    # Signal generated on day 1 close; must execute on day 2 open (12.0), NOT day 1 close (10.0)
    bars = _bars_from_rows(
        [
            ("2024-01-02", "600000.SH", 10.0, 10.0, 10.0),
            ("2024-01-03", "600000.SH", 10.5, 10.8, 10.0),
            ("2024-01-04", "600000.SH", 10.8, 11.0, 10.8),
        ]
    )
    tw = pd.DataFrame([{"date": "2024-01-02", "code": "600000.SH", "weight": 1.0}])
    cfg = BacktestConfig(
        initial_cash=100_000.0,
        costs=CostConfig(commission=0.0, stamp_tax_before_cut=0.0, stamp_tax_after_cut=0.0, slippage=0.0),
    )
    res = BacktestEngine(tw, bars, cfg).run()
    assert len(res.trades) == 1
    trade = res.trades.iloc[0]
    assert trade["date"] == pd.Timestamp("2024-01-03")
    assert trade["signal_date"] == pd.Timestamp("2024-01-02")
    assert trade["price"] == pytest.approx(10.5)


def test_limit_up_buy_and_limit_down_sell_rejected():
    bars = _bars_from_rows(
        [
            ("2024-01-02", "600000.SH", 10.0, 10.0, 10.0),
            # Day 2 opens at +10% limit up -> buy MUST be rejected
            ("2024-01-03", "600000.SH", 11.0, 11.0, 10.0),
            # Day 3 normal -> buy succeeds
            ("2024-01-04", "600000.SH", 11.0, 11.0, 11.0),
            # Day 4 opens at -10% limit down -> sell MUST be rejected
            ("2024-01-05", "600000.SH", 9.9, 9.9, 11.0),
        ]
    )
    tw = pd.DataFrame(
        [
            {"date": "2024-01-02", "code": "600000.SH", "weight": 1.0},  # exec 01-03 -> limit_up_buy
            {"date": "2024-01-03", "code": "600000.SH", "weight": 1.0},  # exec 01-04 -> buy OK
            {"date": "2024-01-04", "code": "600000.SH", "weight": 0.0},  # exec 01-05 -> limit_down_sell
        ]
    )
    res = BacktestEngine(tw, bars, BacktestConfig.realistic(initial_cash=50_000)).run()
    reasons = list(res.rejections["reason"])
    assert "limit_up_buy" in reasons
    assert "limit_down_sell" in reasons
    assert len(res.trades) == 1
    assert res.trades.iloc[0]["side"] == "buy"


def test_t1_prevents_same_day_sell():
    # Two signals land on the same execution day (weekend signal + Friday signal)
    bars = _bars_from_rows(
        [
            ("2024-01-05", "600000.SH", 10.0, 10.0, 10.0),  # Friday
            ("2024-01-08", "600000.SH", 10.0, 10.2, 10.0),  # Monday
            ("2024-01-09", "600000.SH", 10.2, 10.3, 10.2),  # Tuesday
        ]
    )
    tw = pd.DataFrame(
        [
            {"date": "2024-01-05", "code": "600000.SH", "weight": 1.0},  # buys on Monday
            {"date": "2024-01-06", "code": "600000.SH", "weight": 0.0},  # tries to sell on Monday -> T+1 frozen!
        ]
    )
    res = BacktestEngine(tw, bars, BacktestConfig.realistic(initial_cash=50_000)).run()
    assert "t1_frozen" in list(res.rejections["reason"])
    assert list(res.trades["side"]) == ["buy"]


def test_suspension_carries_last_close_and_rejects_orders():
    bars = _bars_from_rows(
        [
            ("2024-01-02", "600000.SH", 10.0, 10.0, 10.0),
            ("2024-01-03", "600000.SH", 10.0, 10.5, 10.0),
            # 2024-01-04: 600000.SH suspended (missing), market open via 000001.SZ
            ("2024-01-02", "000001.SZ", 20.0, 20.0, 20.0),
            ("2024-01-03", "000001.SZ", 20.0, 20.0, 20.0),
            ("2024-01-04", "000001.SZ", 20.0, 20.0, 20.0),
        ]
    )
    tw = pd.DataFrame(
        [
            {"date": "2024-01-02", "code": "600000.SH", "weight": 0.5},  # buys on 01-03
            {"date": "2024-01-03", "code": "600000.SH", "weight": 0.0},  # sell on 01-04 -> suspended
        ]
    )
    res = BacktestEngine(tw, bars, BacktestConfig.realistic(initial_cash=100_000)).run()
    assert "suspended" in list(res.rejections["reason"])
    # NAV on 01-04 remains unchanged from 01-03 because suspended stock carries 10.5 close
    assert res.nav.loc["2024-01-04"] == pytest.approx(res.nav.loc["2024-01-03"])


def test_naive_vs_realistic_end_to_end():
    bars, bench = generate_sample_market(n_stocks=20, n_days=160, seed=7)
    df = bars.sort_values(["code", "date"]).copy()
    df["sig"] = -df.groupby("code")["close"].pct_change(5)
    dates = sorted(df["date"].unique())[10::10]
    tw = pd.concat(
        [
            df[df["date"] == d].dropna(subset=["sig"]).nlargest(5, "sig")[["date", "code"]].assign(weight=0.2)
            for d in dates
        ],
        ignore_index=True,
    )
    res_naive = BacktestEngine(tw, bars, BacktestConfig.naive()).run()
    res_real = BacktestEngine(tw, bars, BacktestConfig.realistic()).run()
    assert res_naive.summary(bench)["total_cost"] == 0.0
    assert res_real.summary(bench)["total_cost"] > 0.0
    assert len(res_real.nav) == len(res_naive.nav)


def test_cash_yield_accrues_on_idle_cash():
    bars = _bars_from_rows(
        [
            ("2024-01-02", "600000.SH", 10.0, 10.0, 10.0),
            ("2024-01-03", "600000.SH", 10.0, 10.0, 10.0),
        ]
    )
    tw = pd.DataFrame(columns=["date", "code", "weight"])
    res = BacktestEngine(tw, bars, BacktestConfig.realistic(initial_cash=100_000, cash_yield=0.0252)).run()
    assert res.nav.iloc[-1] > 100_000.0
    assert res.nav.iloc[0] == pytest.approx(100_000.0 * (1.0 + 0.0252 / 252.0))
