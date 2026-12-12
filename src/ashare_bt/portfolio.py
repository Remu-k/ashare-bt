"""Multi-factor combination, Top-N portfolio construction, and PIT financial alignment.

All dynamic factor weighting methods enforce a strict ``horizon + 1`` trading-day
shift so that forward returns spanning ``[t, t + horizon]`` are NEVER used to
compute factor weights on or before ``t + horizon``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_MIN_IC_OBS = 5


def _resolve_horizon(horizon: int) -> int:
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError(f"horizon must be a positive integer (trading days), got {horizon!r}")
    return int(horizon)


def _fwd_series(forward_ret: pd.Series | pd.DataFrame) -> pd.Series:
    if isinstance(forward_ret, pd.Series):
        return forward_ret.rename("fwd_ret")
    if not {"date", "code", "fwd_ret"}.issubset(forward_ret.columns):
        raise ValueError("forward_ret DataFrame must contain columns ('date', 'code', 'fwd_ret')")
    df = forward_ret.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    return df.set_index(["date", "code"])["fwd_ret"]


def _normalize_scores_index(scores: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(scores.index, pd.MultiIndex) or scores.index.names[:2] != ["date", "code"]:
        raise ValueError("scores must have a MultiIndex with levels ('date', 'code')")
    out = scores.copy()
    dates = pd.to_datetime(out.index.get_level_values("date")).normalize()
    codes = out.index.get_level_values("code").astype(str)
    out.index = pd.MultiIndex.from_arrays([dates, codes], names=["date", "code"])
    return out.sort_index()


def _ic_matrix(scores: pd.DataFrame, forward_ret: pd.Series | pd.DataFrame) -> pd.DataFrame:
    sc = _normalize_scores_index(scores)
    fwd = _fwd_series(forward_ret)
    joined = sc.join(fwd, how="inner")

    def _ics(g: pd.DataFrame) -> pd.Series:
        res: dict[str, float] = {}
        f_std = g["fwd_ret"].std()
        for col in sc.columns:
            if len(g) < _MIN_IC_OBS or g[col].std() == 0 or f_std == 0 or pd.isna(f_std):
                res[col] = float("nan")
            else:
                res[col] = float(g[col].corr(g["fwd_ret"], method="spearman"))
        return pd.Series(res)

    return joined.groupby(level="date", sort=True).apply(_ics, include_groups=False)


def equal_weight(scores: pd.DataFrame) -> pd.Series:
    """Return static equal weights (``1 / K``) across all factor columns."""
    k = scores.shape[1]
    if k == 0:
        raise ValueError("scores must contain at least one factor column")
    return pd.Series(1.0 / k, index=scores.columns, dtype=float)


def ic_weight(
    scores: pd.DataFrame,
    forward_ret: pd.Series | pd.DataFrame,
    *,
    window: int = 12,
    horizon: int = 20,
) -> pd.DataFrame:
    """Rolling historical RankIC weighting with strict ``horizon + 1`` look-ahead shift.

    Weights are signed and normalized by ``sum(|w|) = 1``.
    """
    h = _resolve_horizon(horizon)
    ic = _ic_matrix(scores, forward_ret)
    min_p = max(3, window // 4)
    w = ic.rolling(window, min_periods=min_p).mean().shift(h + 1)
    norm = w.abs().sum(axis=1).replace(0.0, np.nan)
    return w.div(norm, axis=0)


def max_icir_weight(
    scores: pd.DataFrame,
    forward_ret: pd.Series | pd.DataFrame,
    *,
    window: int = 12,
    horizon: int = 20,
    ridge_scale: float = 0.01,
) -> pd.DataFrame:
    """Rolling Max-ICIR weights (regularized ``Sigma^{-1} mu``) with ``horizon + 1`` lag."""
    h = _resolve_horizon(horizon)
    shift_n = h + 1
    ic = _ic_matrix(scores, forward_ret)
    min_obs = max(4, window // 3)
    cols = ic.columns
    weights: dict[pd.Timestamp, np.ndarray] = {}

    for i, d in enumerate(ic.index):
        end = i - shift_n + 1
        if end <= 0:
            continue
        hist = ic.iloc[max(0, end - window) : end].dropna(how="all").fillna(0.0)
        if len(hist) < min_obs:
            continue
        mu = hist.mean().to_numpy(dtype=float)
        sigma = hist.cov().to_numpy(dtype=float)
        if sigma.ndim == 0:
            sigma = np.array([[float(sigma)]], dtype=float)
        diag_mean = float(np.nanmean(np.diag(sigma))) if len(cols) > 0 else 0.0
        if not np.isfinite(diag_mean):
            diag_mean = 0.0
        sigma = np.nan_to_num(sigma, nan=0.0) + np.eye(len(cols)) * (diag_mean * ridge_scale + 1e-8)
        try:
            w = np.linalg.solve(sigma, mu)
        except np.linalg.LinAlgError:
            w = mu
        weights[d] = w

    if not weights:
        return pd.DataFrame(index=ic.index, columns=cols, dtype=float)
    wdf = pd.DataFrame.from_dict(weights, orient="index", columns=cols).reindex(ic.index)
    norm = wdf.abs().sum(axis=1).replace(0.0, np.nan)
    return wdf.div(norm, axis=0)


def combine_factors(scores: pd.DataFrame, weights: pd.Series | pd.DataFrame) -> pd.DataFrame:
    """Combine cross-sectional factor scores into a long ``(date, code, score)`` table.

    Missing factor values for an individual stock are handled by re-normalizing the
    remaining valid factors' ``|w|`` sum to 1, preventing coverage-driven score bias.
    Periods before dynamic weights warm up automatically fall back to equal weight.
    """
    sc = _normalize_scores_index(scores)
    if isinstance(weights, pd.Series):
        w_static = weights.reindex(sc.columns).fillna(0.0)
        denom = sc.notna().mul(w_static.abs(), axis=1).sum(axis=1).replace(0.0, np.nan)
        comp = sc.mul(w_static, axis=1).sum(axis=1, min_count=1) / denom
        return comp.rename("score").reset_index()

    w_df = weights.copy()
    w_df.index = pd.to_datetime(w_df.index).normalize()
    w_aligned = w_df.reindex(sc.index.get_level_values("date")).ffill()
    w_aligned = w_aligned.reindex(columns=sc.columns).fillna(1.0 / sc.shape[1])
    w_aligned.index = sc.index
    denom = sc.notna().mul(w_aligned.abs()).sum(axis=1).replace(0.0, np.nan)
    comp = sc.mul(w_aligned).sum(axis=1, min_count=1) / denom
    return comp.rename("score").reset_index()


def _rebalance_dates(dates: pd.DatetimeIndex, freq: str) -> pd.DatetimeIndex:
    freq_u = freq.upper()
    if freq_u == "D":
        return dates
    s = pd.Series(dates, index=dates)
    if freq_u == "M":
        key = [dates.year, dates.month]
    elif freq_u == "Q":
        key = [dates.year, dates.quarter]
    elif freq_u == "W":
        iso = dates.isocalendar()
        key = [iso.year.to_numpy(), iso.week.to_numpy()]
    else:
        raise ValueError(f"freq must be one of 'D', 'W', 'M', 'Q', got {freq!r}")
    return pd.DatetimeIndex(s.groupby(key).min().to_numpy())


def _cap_weights(w: pd.Series, max_weight: float) -> pd.Series:
    n = len(w)
    if n == 0:
        return w
    cap = max(float(max_weight), 1.0 / n)
    out = w.astype(float).copy()
    total = float(out.sum())
    if total <= 0:
        return pd.Series(1.0 / n, index=w.index, dtype=float)
    out = out / total
    for _ in range(n + 5):
        over = out > cap + 1e-12
        if not over.any():
            break
        excess = float((out[over] - cap).sum())
        out[over] = cap
        under = out < cap - 1e-12
        if not under.any():
            break
        under_sum = float(out[under].sum())
        if under_sum > 0:
            out[under] += excess * out[under] / under_sum
        else:
            out[under] += excess / int(under.sum())
    return out / float(out.sum())


def build_top_n_weights(
    scores: pd.DataFrame,
    *,
    score_col: str = "score",
    top_n: int = 20,
    freq: str = "M",
    weighting: str = "equal",
    max_weight: float = 0.10,
    market_cap: pd.DataFrame | None = None,
    size_exclude_quantile: float = 0.0,
    exclude_st: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build rebalance target weights ``(date, code, weight)`` from composite scores.

    Parameters
    ----------
    scores:
        Long DataFrame containing ``('date', 'code', score_col)``.
    top_n:
        Number of highest-scoring stocks selected at each rebalance date.
    freq:
        Rebalance frequency: ``'D'``, ``'W'``, ``'M'``, or ``'Q'``.
    weighting:
        ``'equal'`` or ``'score'`` (shifted-positive linear score weighting).
    max_weight:
        Per-stock weight cap (relaxed to ``1/n`` if ``n * max_weight < 1``).
    market_cap:
        Optional DataFrame ``('date', 'code', 'total_mv')`` used when
        ``size_exclude_quantile > 0`` to drop bottom micro-cap shells (CH-3).
    size_exclude_quantile:
        Fraction of smallest stocks to exclude per date (e.g., ``0.30``).
    exclude_st:
        Optional DataFrame ``('date', 'code', 'is_st')`` to filter out ST stocks
        point-in-time on each rebalance date.
    """
    if weighting not in {"equal", "score"}:
        raise ValueError(f"weighting must be 'equal' or 'score', got {weighting!r}")
    if top_n < 1:
        raise ValueError(f"top_n must be >= 1, got {top_n}")

    df = scores[["date", "code", score_col]].copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["code"] = df["code"].astype(str)

    if market_cap is not None and size_exclude_quantile > 0:
        mc = market_cap[["date", "code", "total_mv"]].copy()
        mc["date"] = pd.to_datetime(mc["date"]).dt.normalize()
        mc["code"] = mc["code"].astype(str)
        df = df.merge(mc, on=["date", "code"], how="left")
        thresh = df.groupby("date")["total_mv"].transform(lambda s: s.quantile(size_exclude_quantile))
        df = df[df["total_mv"].isna() | (df["total_mv"] >= thresh)]

    if exclude_st is not None and "is_st" in exclude_st.columns:
        st = exclude_st[["date", "code", "is_st"]].copy()
        st["date"] = pd.to_datetime(st["date"]).dt.normalize()
        st["code"] = st["code"].astype(str)
        df = df.merge(st, on=["date", "code"], how="left")
        df = df[~df["is_st"].fillna(False).astype(bool)]

    df = df.dropna(subset=[score_col])
    if df.empty:
        return pd.DataFrame(columns=["date", "code", "weight"])

    rebal_dates = _rebalance_dates(pd.DatetimeIndex(sorted(df["date"].unique())), freq=freq)
    parts: list[pd.DataFrame] = []
    for d in rebal_dates:
        g = df[df["date"] == d].sort_values(score_col, ascending=False)
        n = min(top_n, len(g))
        if n == 0:
            continue
        top = g.head(n)
        if weighting == "score":
            shifted = top[score_col] - top[score_col].min() + 1e-9
            w = shifted / shifted.sum()
        else:
            w = pd.Series(1.0 / n, index=top.index, dtype=float)
        w = _cap_weights(w, max_weight=max_weight)
        parts.append(
            pd.DataFrame({"date": d, "code": top["code"].to_numpy(), "weight": w.to_numpy()})
        )

    if not parts:
        return pd.DataFrame(columns=["date", "code", "weight"])
    return pd.concat(parts, ignore_index=True)


def align_pit_financial(
    bars: pd.DataFrame,
    financials: pd.DataFrame,
    *,
    value_cols: list[str] | tuple[str, ...] = ("roe",),
    mode: str = "pit",
    ann_date_col: str = "ann_date",
    report_date_col: str = "end_date",
) -> pd.DataFrame:
    """Align quarterly financial data to daily bars via PIT or naive report-date mode.

    Parameters
    ----------
    bars:
        Daily bar panel with ``('date', 'code')``.
    financials:
        Financial statement table containing ``code``, ``ann_date_col``,
        ``report_date_col``, and ``value_cols``.
    mode:
        - ``"pit"`` (recommended, look-ahead-free): joins on ``ann_date`` (disclosure date),
          taking the latest statement disclosed on or before each trading date.
        - ``"report_date"`` (naive look-ahead benchmark ONLY): joins on fiscal period
          ``end_date``, simulating the common mistake of using earnings before they were
          publicly announced.
    """
    if mode not in {"pit", "report_date"}:
        raise ValueError(f"mode must be 'pit' or 'report_date', got {mode!r}")

    eff_col = ann_date_col if mode == "pit" else report_date_col
    cols = list(value_cols)
    required_fin = {"code", eff_col, *cols}
    missing = required_fin - set(financials.columns)
    if missing:
        raise ValueError(f"financials missing columns: {sorted(missing)}")

    left = bars[["date", "code"]].copy()
    left["date"] = pd.to_datetime(left["date"]).dt.normalize()
    left["code"] = left["code"].astype(str)
    left = left.sort_values(["date", "code"]).reset_index(drop=True)

    right = financials[["code", eff_col, *cols]].copy()
    right["code"] = right["code"].astype(str)
    right["eff_date"] = pd.to_datetime(right[eff_col]).dt.normalize()
    right = right.dropna(subset=["eff_date"])
    if report_date_col in financials.columns and report_date_col != eff_col:
        right["_rep"] = pd.to_datetime(financials.loc[right.index, report_date_col]).dt.normalize()
        right = right.sort_values(["eff_date", "_rep"]).drop_duplicates(
            subset=["code", "eff_date"], keep="last"
        )
        right = right.drop(columns=["_rep"])
    else:
        right = right.sort_values(["eff_date", "code"]).drop_duplicates(
            subset=["code", "eff_date"], keep="last"
        )

    merged = pd.merge_asof(
        left.sort_values("date"),
        right[["code", "eff_date", *cols]].sort_values("eff_date"),
        left_on="date",
        right_on="eff_date",
        by="code",
        direction="backward",
    )
    return merged[["date", "code", *cols]].sort_values(["date", "code"]).reset_index(drop=True)
