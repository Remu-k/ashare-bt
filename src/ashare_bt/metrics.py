"""Performance metrics, Newey-West HAC statistics, and Deflated Sharpe Ratio."""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252
DEFAULT_RISK_FREE = 0.02
DEFAULT_HAC_SENSITIVITY_LAGS = (0, 5, 21)


def resolve_hac_maxlags(n: int, maxlags: int | None = None) -> int:
    """Resolve Newey-West bandwidth (defaults to floor(4 * (n / 100)^(2/9)))."""
    if maxlags is None:
        maxlags = int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))) if n else 0
    if isinstance(maxlags, bool) or not isinstance(maxlags, (int, np.integer)) or maxlags < 0:
        raise ValueError("maxlags must be a non-negative integer or None")
    return min(int(maxlags), max(int(n) - 2, 0))


def hac_mean_tstat(values: pd.Series, maxlags: int | None = None) -> float:
    """Newey-West HAC t-statistic for the mean of a time series (Bartlett kernel)."""
    series = pd.Series(values).dropna()
    n = len(series)
    if n < 3:
        return float("nan")
    import statsmodels.api as sm

    lags = resolve_hac_maxlags(n, maxlags)
    res = sm.OLS(series.to_numpy(dtype=float), np.ones((n, 1))).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags}
    )
    return float(res.tvalues[0])


def hac_icir_sensitivity(
    values: pd.Series, bandwidths: tuple[int, ...] = DEFAULT_HAC_SENSITIVITY_LAGS
) -> list[dict]:
    """Compute HAC ICIR and t-stat across candidate bandwidths plus automatic lag."""
    series = pd.Series(values).dropna()
    n = len(series)
    if n == 0:
        return []
    candidates = list(bandwidths) + [resolve_hac_maxlags(n)]
    rows: list[dict] = []
    seen: set[int] = set()
    for requested in candidates:
        lags = resolve_hac_maxlags(n, requested)
        if lags in seen:
            continue
        seen.add(lags)
        t_stat = hac_mean_tstat(series, maxlags=lags)
        rows.append(
            {
                "hac_maxlags": lags,
                "ICIR_HAC": float(t_stat / np.sqrt(n)) if np.isfinite(t_stat) else float("nan"),
                "t_stat_HAC": t_stat,
            }
        )
    return rows


def annual_return(nav: pd.Series, trading_days: int = TRADING_DAYS) -> float:
    """Geometric annualized return from a NAV series."""
    if len(nav) < 2 or nav.iloc[0] <= 0:
        return float("nan")
    n_years = len(nav) / trading_days
    return float((nav.iloc[-1] / nav.iloc[0]) ** (1.0 / n_years) - 1.0)


def annual_volatility(returns: pd.Series, trading_days: int = TRADING_DAYS) -> float:
    """Annualized standard deviation of daily returns."""
    if len(returns) < 2:
        return float("nan")
    return float(returns.std() * np.sqrt(trading_days))


def sharpe_ratio(
    returns: pd.Series, rf: float = DEFAULT_RISK_FREE, trading_days: int = TRADING_DAYS
) -> float:
    """Annualized Sharpe ratio."""
    if len(returns) < 2:
        return float("nan")
    ann_ret = float((1.0 + returns).prod() ** (trading_days / len(returns)) - 1.0)
    vol = annual_volatility(returns, trading_days=trading_days)
    return float((ann_ret - rf) / vol) if vol > 0 else float("nan")


def max_drawdown(nav: pd.Series) -> float:
    """Maximum peak-to-trough drawdown (negative number)."""
    if len(nav) == 0:
        return float("nan")
    return float((nav / nav.cummax() - 1.0).min())


def calmar_ratio(nav: pd.Series, trading_days: int = TRADING_DAYS) -> float:
    """Calmar ratio = annualized return / |max drawdown|."""
    mdd = abs(max_drawdown(nav))
    if not np.isfinite(mdd) or mdd == 0:
        return float("nan")
    return float(annual_return(nav, trading_days=trading_days) / mdd)


def information_ratio(
    returns: pd.Series, benchmark_returns: pd.Series, trading_days: int = TRADING_DAYS
) -> float:
    """Annualized information ratio against benchmark returns."""
    excess = (returns - benchmark_returns.reindex(returns.index)).dropna()
    if len(excess) < 2:
        return float("nan")
    std = float(excess.std())
    return float(excess.mean() / std * np.sqrt(trading_days)) if std > 0 else float("nan")


def monthly_win_rate(returns: pd.Series, benchmark_returns: pd.Series | None = None) -> float:
    """Fraction of months with positive (or positive excess) compounded return."""
    if len(returns) == 0:
        return float("nan")
    monthly = returns.resample("ME").apply(lambda x: (1.0 + x).prod() - 1.0)
    if benchmark_returns is not None:
        bench = benchmark_returns.resample("ME").apply(lambda x: (1.0 + x).prod() - 1.0)
        monthly = (monthly - bench.reindex(monthly.index)).dropna()
    return float((monthly > 0).mean()) if len(monthly) > 0 else float("nan")


def deflated_sharpe(
    sharpe: float,
    n_trials: int,
    returns: pd.Series,
    *,
    annualized: bool = True,
    trading_days: int = TRADING_DAYS,
) -> float:
    """Deflated Sharpe Ratio (Bailey & López de Prado, 2014).

    Estimates P(SR_true > 0 | observed Sharpe, ``n_trials`` independent trials),
    accounting for skewness, excess kurtosis, and multiple-testing selection bias.

    Parameters
    ----------
    sharpe:
        Observed Sharpe ratio (annualized by default when ``annualized=True``,
        matching :func:`sharpe_ratio`). Converted internally to per-period
        units so it aligns with the sample frequency of ``returns``.
    n_trials:
        Number of independent strategy/parameter trials evaluated.
    returns:
        Per-period return series (e.g. daily returns).
    annualized:
        Whether ``sharpe`` is annualized (default ``True``).
    """
    from scipy.stats import norm

    ret = pd.Series(returns).dropna()
    n = len(ret)
    if n < 10 or n_trials < 1 or not np.isfinite(sharpe):
        return float("nan")

    sr_period = float(sharpe) / np.sqrt(trading_days) if annualized else float(sharpe)
    g3 = float(ret.skew())
    g4 = float(ret.kurtosis()) + 3.0
    var_sr = (1.0 - g3 * sr_period + (g4 - 1.0) / 4.0 * sr_period**2) / (n - 1)
    if var_sr <= 0:
        return float("nan")
    if n_trials == 1:
        return float(norm.cdf(sr_period / np.sqrt(var_sr)))
    emc = 0.5772156649015329
    e_max_sr = np.sqrt(var_sr) * (
        (1.0 - emc) * norm.ppf(1.0 - 1.0 / n_trials)
        + emc * norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    )
    return float(norm.cdf((sr_period - e_max_sr) / np.sqrt(var_sr)))


def performance_report(
    nav: pd.Series,
    benchmark_nav: pd.Series | None = None,
    *,
    rf: float = DEFAULT_RISK_FREE,
    n_trials: int | None = None,
) -> dict:
    """Compute a complete dictionary of portfolio performance metrics."""
    returns = nav.pct_change().dropna()
    sr = sharpe_ratio(returns, rf=rf)
    report: dict = {
        "annual_return": annual_return(nav),
        "annual_volatility": annual_volatility(returns),
        "sharpe_ratio": sr,
        "max_drawdown": max_drawdown(nav),
        "calmar_ratio": calmar_ratio(nav),
        "monthly_win_rate": monthly_win_rate(returns),
        "days": int(len(nav)),
    }
    if n_trials is not None:
        report["deflated_sharpe"] = deflated_sharpe(sr, n_trials=n_trials, returns=returns)
    if benchmark_nav is not None:
        bench_aligned = benchmark_nav.reindex(nav.index).dropna()
        bench_ret = bench_aligned.pct_change().dropna()
        report["benchmark_annual_return"] = annual_return(bench_aligned)
        report["excess_annual_return"] = report["annual_return"] - report["benchmark_annual_return"]
        report["information_ratio"] = information_ratio(returns, bench_ret)
        report["monthly_win_rate_vs_benchmark"] = monthly_win_rate(returns, bench_ret)
    return report
