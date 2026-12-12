"""Tests for multi-factor combination, PIT alignment, plotting, and CLI."""

from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ashare_bt import (  # noqa: E402
    BacktestConfig,
    BacktestEngine,
    FactorTester,
    align_pit_financial,
    build_top_n_weights,
    combine_factors,
    deflated_sharpe,
    equal_weight,
    generate_sample_market,
    ic_weight,
    max_icir_weight,
    plot_ab_comparison,
    plot_deflated_sharpe,
    plot_quintile_returns,
    sharpe_ratio,
)
from ashare_bt.cli import _upsert_env_key, main as cli_main  # noqa: E402


def _make_factor_panel():
    bars, bench = generate_sample_market(n_stocks=24, n_days=160, seed=11)
    df = bars.sort_values(["code", "date"]).copy()
    df["f1"] = -df.groupby("code")["close"].pct_change(5)
    df["f2"] = df.groupby("code")["close"].pct_change(20)
    df["fwd_ret"] = df.groupby("code")["close"].pct_change(5).shift(-5)
    panel = df.dropna(subset=["f1", "f2", "fwd_ret"])
    scores = panel.set_index(["date", "code"])[["f1", "f2"]]
    fwd = panel.set_index(["date", "code"])["fwd_ret"]
    return bars, bench, scores, fwd


def test_ic_and_icir_weights_have_no_lookahead():
    _, _, scores, fwd = _make_factor_panel()
    horizon = 5
    w_ic_1 = ic_weight(scores, fwd, window=10, horizon=horizon)
    w_icir_1 = max_icir_weight(scores, fwd, window=10, horizon=horizon)

    # Perturb forward returns strictly AFTER cutoff date t_cut
    dates = sorted(scores.index.get_level_values("date").unique())
    t_cut_idx = 40
    t_cut = dates[t_cut_idx]
    fwd_perturbed = fwd.copy()
    mask_future = fwd_perturbed.index.get_level_values("date") >= t_cut
    fwd_perturbed.loc[mask_future] = -fwd_perturbed.loc[mask_future] * 5.0

    w_ic_2 = ic_weight(scores, fwd_perturbed, window=10, horizon=horizon)
    w_icir_2 = max_icir_weight(scores, fwd_perturbed, window=10, horizon=horizon)

    # Because forward returns at t_cut realize at t_cut + horizon, weights up to
    # t_cut + horizon (inclusive) MUST be completely identical!
    safe_dates = dates[: t_cut_idx + horizon + 1]
    pd.testing.assert_frame_equal(w_ic_1.loc[safe_dates], w_ic_2.loc[safe_dates])
    pd.testing.assert_frame_equal(w_icir_1.loc[safe_dates], w_icir_2.loc[safe_dates])


def test_combine_factors_renormalizes_missing_values():
    idx = pd.MultiIndex.from_tuples(
        [
            (pd.Timestamp("2024-01-02"), "000001.SZ"),
            (pd.Timestamp("2024-01-02"), "000002.SZ"),
        ],
        names=["date", "code"],
    )
    scores = pd.DataFrame({"f1": [2.0, 2.0], "f2": [2.0, np.nan]}, index=idx)
    w = equal_weight(scores)
    comp = combine_factors(scores, w).set_index(["date", "code"])["score"]
    # Stock 2 has NaN on f2; after re-normalizing by valid |w|, its score must still be 2.0 (not 1.0)
    assert comp.loc[(pd.Timestamp("2024-01-02"), "000001.SZ")] == pytest.approx(2.0)
    assert comp.loc[(pd.Timestamp("2024-01-02"), "000002.SZ")] == pytest.approx(2.0)


def test_build_top_n_weights_caps_and_filters():
    bars, _, scores, _ = _make_factor_panel()
    comp = combine_factors(scores, equal_weight(scores))
    tw = build_top_n_weights(
        comp,
        top_n=8,
        freq="M",
        weighting="score",
        max_weight=0.18,
        market_cap=bars[["date", "code", "total_mv"]],
        size_exclude_quantile=0.30,
        exclude_st=bars[["date", "code", "is_st"]],
    )
    assert not tw.empty
    # Every rebalance date sums to 1.0 and respects max_weight
    for _, grp in tw.groupby("date"):
        assert grp["weight"].sum() == pytest.approx(1.0, abs=1e-6)
        assert grp["weight"].max() <= 0.18 + 1e-6
    # Verify ST stocks were excluded
    st_codes = set(bars.loc[bars["is_st"], "code"].unique())
    assert set(tw["code"]).isdisjoint(st_codes)


def test_align_pit_financial_prevents_lookahead():
    bars = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-03-31", "2024-04-15", "2024-04-28", "2024-05-06"]),
            "code": ["600000.SH"] * 4,
        }
    )
    fin = pd.DataFrame(
        {
            "code": ["600000.SH", "600000.SH"],
            "end_date": pd.to_datetime(["2023-12-31", "2024-03-31"]),
            "ann_date": pd.to_datetime(["2024-03-20", "2024-04-28"]),
            "roe": [10.0, 18.0],
        }
    )
    pit = align_pit_financial(bars, fin, value_cols=("roe",), mode="pit")
    naive = align_pit_financial(bars, fin, value_cols=("roe",), mode="report_date")

    # On 2024-04-15, Q1 2024 (ann_date=2024-04-28) has NOT been announced yet!
    pit_apr15 = pit.loc[pit["date"] == pd.Timestamp("2024-04-15"), "roe"].iloc[0]
    naive_apr15 = naive.loc[naive["date"] == pd.Timestamp("2024-04-15"), "roe"].iloc[0]
    assert pit_apr15 == pytest.approx(10.0)
    assert naive_apr15 == pytest.approx(18.0)

    # On 2024-04-28 (disclosure date), PIT switches cleanly to 18.0
    pit_apr28 = pit.loc[pit["date"] == pd.Timestamp("2024-04-28"), "roe"].iloc[0]
    assert pit_apr28 == pytest.approx(18.0)


def test_plotting_helpers_save_pngs(tmp_path):
    bars, bench, scores, fwd = _make_factor_panel()
    comp = combine_factors(scores, equal_weight(scores))
    tw = build_top_n_weights(comp, top_n=6, freq="W")
    res_naive = BacktestEngine(tw, bars, BacktestConfig.naive()).run()
    res_real = BacktestEngine(tw, bars, BacktestConfig.realistic()).run()

    p1 = tmp_path / "nav.png"
    fig1 = res_real.plot(benchmark_nav=bench, save_path=str(p1))
    plt.close(fig1)
    assert p1.exists() and p1.stat().st_size > 10_000

    p2 = tmp_path / "ab.png"
    fig2 = plot_ab_comparison(res_naive, res_real, bench, save_path=p2)
    plt.close(fig2)
    assert p2.exists() and p2.stat().st_size > 10_000

    tester = FactorTester(
        comp.rename(columns={"score": "value"}),
        fwd.reset_index(),
    )
    p3 = tmp_path / "quintile.png"
    fig3 = plot_quintile_returns(tester.layered_returns(5), save_path=p3)
    plt.close(fig3)
    assert p3.exists() and p3.stat().st_size > 10_000

    rng = np.random.default_rng(7)
    r = pd.Series(rng.normal(0, 0.01, 252))
    sr = sharpe_ratio(r, rf=0.0)
    df_dsr = pd.DataFrame(
        [
            {"n_trials": k, "best_observed_sharpe": max(0.2, sr + 0.1 * i), "deflated_sharpe_prob": deflated_sharpe(max(0.2, sr + 0.1 * i), n_trials=k, returns=r)}
            for i, k in enumerate([1, 10, 100])
        ]
    )
    p4 = tmp_path / "dsr.png"
    fig4 = plot_deflated_sharpe(df_dsr, save_path=p4)
    plt.close(fig4)
    assert p4.exists() and p4.stat().st_size > 10_000


def test_cli_selftest_demo_and_env_helper(tmp_path):
    assert cli_main(["selftest"]) == 0
    assert cli_main(["demo", "--no-plot"]) == 0

    env_file = tmp_path / ".env"
    assert cli_main(["config-tushare", "--env-file", str(env_file), "--check"]) in {0, 1}
    _upsert_env_key(env_file, "TUSHARE_TOKEN", "dummy_local_test_value")
    assert cli_main(["config-tushare", "--env-file", str(env_file), "--check"]) == 0
    _upsert_env_key(env_file, "TUSHARE_TOKEN", "updated_value")
    assert env_file.read_text(encoding="utf-8").count("TUSHARE_TOKEN=") == 1
