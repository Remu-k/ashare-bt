"""Cross-sectional factor preprocessing and triple-evidence validation toolkit.

Preprocessing pipeline (per date, cross-sectional):
    1. MAD winsorization
    2. Z-Score standardization
    3. Optional log(market-cap) + industry OLS neutralization + re-standardization

Validation (triple evidence chain):
    1. IC / RankIC with Newey-West HAC ICIR & t-stat (plus lag sensitivity)
    2. Quintile / quantile stratified returns
    3. Fama-MacBeth cross-sectional regression with Newey-West HAC t-stat
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ashare_bt.metrics import (
    DEFAULT_HAC_SENSITIVITY_LAGS,
    hac_icir_sensitivity,
    hac_mean_tstat,
    resolve_hac_maxlags,
)


def winsorize_mad(factor: pd.DataFrame, n: float = 3.0, value_col: str = "value") -> pd.DataFrame:
    """Clip cross-sectional outliers outside [median - n*MAD, median + n*MAD]."""

    def _clip(s: pd.Series) -> pd.Series:
        med = s.median()
        mad = (s - med).abs().median()
        if mad == 0 or np.isnan(mad):
            return s
        return s.clip(med - n * mad, med + n * mad)

    out = factor.copy()
    out[value_col] = out.groupby("date")[value_col].transform(_clip)
    return out


def zscore(factor: pd.DataFrame, value_col: str = "value") -> pd.DataFrame:
    """Cross-sectional Z-Score standardization."""

    def _norm(s: pd.Series) -> pd.Series:
        std = s.std()
        if std == 0 or np.isnan(std):
            return s * np.nan
        return (s - s.mean()) / std

    out = factor.copy()
    out[value_col] = out.groupby("date")[value_col].transform(_norm)
    return out


def neutralize(
    factor: pd.DataFrame,
    size: pd.DataFrame,
    industry: pd.DataFrame | None = None,
    value_col: str = "value",
) -> pd.DataFrame:
    """Neutralize factor against log(total_mv) and optional industry dummies via OLS."""
    df = factor.merge(size[["date", "code", "total_mv"]], on=["date", "code"], how="left")
    if industry is not None:
        df = df.merge(industry[["date", "code", "industry"]], on=["date", "code"], how="left")
    else:
        df["industry"] = np.nan

    def _resid(g: pd.DataFrame) -> pd.Series:
        y = g[value_col].astype(float).to_numpy()
        mv = g["total_mv"].astype(float).where(g["total_mv"] > 0)
        ln_mv = np.log(mv).to_numpy()
        cols = [np.ones(len(g)), ln_mv]
        ind = g["industry"]
        if ind.notna().sum() > 0 and ind.nunique(dropna=True) > 1:
            dummies = pd.get_dummies(ind, drop_first=True, dtype=float)
            cols.append(dummies.to_numpy())
        X = np.column_stack(cols)
        mask = np.isfinite(y) & np.isfinite(X).all(axis=1)
        res = np.full(len(g), np.nan)
        if mask.sum() > X.shape[1]:
            beta, *_ = np.linalg.lstsq(X[mask], y[mask], rcond=None)
            res[mask] = y[mask] - X[mask] @ beta
        elif mask.sum() > 0:
            res[mask] = y[mask] - np.nanmean(y[mask])
        return pd.Series(res, index=g.index)

    out = factor.copy()
    resid = pd.concat([_resid(g) for _, g in df.groupby("date")])
    out[value_col] = resid.sort_index().to_numpy()
    return out


def preprocess_factor(
    factor: pd.DataFrame,
    size: pd.DataFrame | None = None,
    industry: pd.DataFrame | None = None,
    *,
    mad_n: float = 3.0,
    value_col: str = "value",
) -> pd.DataFrame:
    """Standard pipeline: MAD winsorize -> Z-Score -> optional neutralize -> Z-Score."""
    out = winsorize_mad(factor, n=mad_n, value_col=value_col)
    out = zscore(out, value_col=value_col)
    if size is not None:
        out = neutralize(out, size=size, industry=industry, value_col=value_col)
        out = zscore(out, value_col=value_col)
    return out


class FactorTester:
    """Run IC/HAC, stratified quintiles, and Fama-MacBeth tests on a factor panel."""

    def __init__(self, factor: pd.DataFrame, forward_ret: pd.DataFrame):
        self.data = factor.merge(forward_ret, on=["date", "code"], how="inner").dropna()

    def ic_series(self, method: str = "spearman") -> pd.Series:
        """Cross-sectional IC series (``spearman`` = RankIC, ``pearson`` = IC)."""

        def _ic(g: pd.DataFrame) -> float:
            if len(g) < 10:
                return float("nan")
            return float(g["value"].corr(g["fwd_ret"], method=method))

        return self.data.groupby("date").apply(_ic, include_groups=False)

    def ic_report(
        self,
        newey_west: bool = True,
        hac_maxlags: int | None = None,
        sensitivity_lags: tuple[int, ...] = DEFAULT_HAC_SENSITIVITY_LAGS,
    ) -> dict:
        """Return traditional and Newey-West HAC IC/RankIC statistics."""
        rank_ic = self.ic_series("spearman").dropna()
        ic = self.ic_series("pearson").dropna()
        n = len(rank_ic)
        std = float(rank_ic.std()) if n > 1 else float("nan")
        mean = float(rank_ic.mean()) if n > 0 else float("nan")
        icir_trad = mean / std if np.isfinite(std) and std > 0 else float("nan")
        t_naive = mean / (std / np.sqrt(n)) if n > 1 and np.isfinite(std) and std > 0 else float("nan")
        t_hac = hac_mean_tstat(rank_ic, maxlags=hac_maxlags)
        icir_hac = float(t_hac / np.sqrt(n)) if n > 0 and np.isfinite(t_hac) else float("nan")

        icir, t_stat = (icir_hac, t_hac) if newey_west else (icir_trad, t_naive)
        return {
            "IC_mean": float(ic.mean()) if len(ic) > 0 else float("nan"),
            "RankIC_mean": mean,
            "RankIC_std": std,
            "ICIR": icir,
            "t_stat": t_stat,
            "ICIR_traditional": icir_trad,
            "t_stat_naive": t_naive,
            "ICIR_HAC": icir_hac,
            "t_stat_HAC": t_hac,
            "hac_maxlags": resolve_hac_maxlags(n, hac_maxlags),
            "hac_sensitivity": hac_icir_sensitivity(rank_ic, sensitivity_lags),
            "positive_ratio": float((rank_ic > 0).mean()) if n > 0 else float("nan"),
            "n_periods": int(n),
        }

    def layered_returns(self, n_groups: int = 5) -> pd.DataFrame:
        """Compute cross-sectional quantile group forward returns per date."""

        def _group_of(s: pd.Series) -> pd.Series:
            return pd.qcut(s.rank(method="first"), n_groups, labels=False, duplicates="drop")

        grouped = self.data.copy()
        grouped["group"] = grouped.groupby("date")["value"].transform(_group_of)
        return grouped.groupby(["date", "group"], observed=True)["fwd_ret"].mean().unstack()

    def fama_macbeth(self, hac_maxlags: int | None = None) -> dict:
        """Fama-MacBeth cross-sectional regression with Newey-West HAC t-stat."""

        def _reg(g: pd.DataFrame) -> float:
            if len(g) < 10 or g["value"].std() == 0:
                return float("nan")
            X = np.column_stack([np.ones(len(g)), g["value"].to_numpy(dtype=float)])
            beta, *_ = np.linalg.lstsq(X, g["fwd_ret"].to_numpy(dtype=float), rcond=None)
            return float(beta[1])

        coefs = self.data.groupby("date").apply(_reg, include_groups=False).dropna()
        return {
            "factor_return_mean": float(coefs.mean()) if len(coefs) > 0 else float("nan"),
            "t_stat": hac_mean_tstat(coefs, maxlags=hac_maxlags),
            "n_periods": int(len(coefs)),
        }

    def full_report(self, n_groups: int = 5, hac_maxlags: int | None = None) -> dict:
        """Return combined IC, stratified quintile, and Fama-MacBeth validation report."""
        layered = self.layered_returns(n_groups=n_groups)
        group_means = layered.mean()
        return {
            "ic": self.ic_report(hac_maxlags=hac_maxlags),
            "layered_group_mean_return": {int(k): float(v) for k, v in group_means.items()},
            "long_short_return": float(group_means.iloc[-1] - group_means.iloc[0])
            if len(group_means) >= 2
            else float("nan"),
            "fama_macbeth": self.fama_macbeth(hac_maxlags=hac_maxlags),
        }
