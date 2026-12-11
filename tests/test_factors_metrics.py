"""Unit tests for factor preprocessing, triple-evidence FactorTester, metrics, and DSR."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ashare_bt import (
    FactorTester,
    deflated_sharpe,
    generate_sample_market,
    hac_mean_tstat,
    performance_report,
    preprocess_factor,
    sharpe_ratio,
)


def test_preprocess_factor_winsorizes_standardizes_and_neutralizes():
    bars, _ = generate_sample_market(n_stocks=30, n_days=40, seed=11)
    factor = bars[["date", "code"]].copy()
    rng = np.random.default_rng(11)
    factor["value"] = rng.normal(0, 1, size=len(factor)) + 0.8 * np.log(bars["total_mv"])
    # Inject extreme outlier on first date
    factor.loc[0, "value"] = 1000.0

    clean = preprocess_factor(
        factor,
        size=bars[["date", "code", "total_mv"]],
        industry=bars[["date", "code", "industry"]],
    )
    # Cross-sectional mean ~ 0, std ~ 1, no extreme outlier remaining
    g = clean.groupby("date")["value"]
    assert g.mean().abs().max() < 1e-8
    assert (g.std() - 1.0).abs().max() < 1e-8
    assert clean["value"].abs().max() < 10.0


def test_factor_tester_triple_evidence_positive_signal():
    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2023-01-02", periods=60)
    codes = [f"{600000 + i:06d}.SH" for i in range(40)]
    rows = []
    for d in dates:
        x = rng.normal(0, 1, size=len(codes))
        y = 0.015 * x + rng.normal(0, 0.03, size=len(codes))
        for c, xi, yi in zip(codes, x, y):
            rows.append((d, c, xi, yi))
    df = pd.DataFrame(rows, columns=["date", "code", "value", "fwd_ret"])
    rep = FactorTester(df[["date", "code", "value"]], df[["date", "code", "fwd_ret"]]).full_report()
    assert rep["ic"]["RankIC_mean"] > 0.25
    assert rep["ic"]["t_stat_HAC"] > 5.0
    assert rep["fama_macbeth"]["t_stat"] > 5.0
    assert rep["long_short_return"] > 0.02
    assert len(rep["ic"]["hac_sensitivity"]) >= 3


def test_deflated_sharpe_penalizes_multiple_testing():
    rng = np.random.default_rng(99)
    rets = pd.Series(rng.normal(0.0004, 0.01, size=252))
    sr = sharpe_ratio(rets, rf=0.0)
    dsr_1 = deflated_sharpe(sr, n_trials=1, returns=rets)
    dsr_100 = deflated_sharpe(sr, n_trials=100, returns=rets)
    assert 0.0 <= dsr_100 < dsr_1 <= 1.0


def test_performance_report_and_hac():
    dates = pd.bdate_range("2023-01-02", periods=252)
    nav = pd.Series(np.linspace(1.0, 1.2, 252), index=dates)
    bench = pd.Series(np.linspace(1.0, 1.05, 252), index=dates)
    rep = performance_report(nav, bench, n_trials=5)
    assert rep["annual_return"] == pytest.approx(0.20, abs=0.01)
    assert rep["excess_annual_return"] > 0.14
    assert rep["max_drawdown"] == pytest.approx(0.0)
    assert "deflated_sharpe" in rep

    t = hac_mean_tstat(pd.Series(np.ones(30) * 0.05 + np.sin(np.arange(30)) * 0.01))
    assert t > 10.0
