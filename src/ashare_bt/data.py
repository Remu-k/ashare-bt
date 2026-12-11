"""Lightweight data adapters (Parquet cache, AKShare, Tushare) and synthetic generator.

Compliance note: ashare-bt NEVER bundles real market data or API credentials.
Users supply their own AKShare/Tushare access and cache locally in Parquet/CSV.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd


class ParquetDataStore:
    """Local file-based cache storing bar panels without any database server."""

    def __init__(self, cache_dir: str | Path = "data_cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, name: str, fmt: str) -> Path:
        return self.cache_dir / f"{name}.{fmt}"

    def save(self, name: str, df: pd.DataFrame) -> Path:
        """Save DataFrame to Parquet (falls back to CSV if pyarrow/fastparquet unavailable)."""
        try:
            p = self._path(name, "parquet")
            df.to_parquet(p, index=False)
            return p
        except ImportError:
            p = self._path(name, "csv")
            df.to_csv(p, index=False)
            return p

    def load(self, name: str) -> pd.DataFrame:
        """Load cached DataFrame from Parquet or CSV."""
        pq = self._path(name, "parquet")
        if pq.exists():
            df = pd.read_parquet(pq)
        else:
            csv = self._path(name, "csv")
            if not csv.exists():
                raise FileNotFoundError(f"No cached dataset named {name!r} in {self.cache_dir}")
            df = pd.read_csv(csv)
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
        return df


def load_akshare_daily(
    codes: list[str],
    start_date: str,
    end_date: str,
    *,
    adjust: str = "hfq",
    cache_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Fetch A-share daily bars via AKShare (no token required).

    Parameters
    ----------
    codes:
        List of 6-digit codes or suffixed codes (e.g. ``["600519.SH", "000001.SZ"]``).
    start_date, end_date:
        ISO dates ``YYYY-MM-DD`` or ``YYYYMMDD``.
    adjust:
        AKShare adjustment flag (``"hfq"`` recommended for backtesting).
    """
    try:
        import akshare as ak
    except ImportError as exc:
        raise ImportError("Install akshare first: pip install 'ashare-bt[akshare]'") from exc

    s_fmt = start_date.replace("-", "")
    e_fmt = end_date.replace("-", "")
    frames: list[pd.DataFrame] = []
    for raw_code in codes:
        symbol = str(raw_code).split(".")[0]
        df = ak.stock_zh_a_hist(
            symbol=symbol, period="daily", start_date=s_fmt, end_date=e_fmt, adjust=adjust
        )
        if df is None or df.empty:
            continue
        out = pd.DataFrame(
            {
                "date": pd.to_datetime(df["日期"]),
                "code": str(raw_code),
                "open": df["开盘"].astype(float),
                "high": df["最高"].astype(float),
                "low": df["最低"].astype(float),
                "close": df["收盘"].astype(float),
                "volume": df["成交量"].astype(float),
            }
        )
        frames.append(out)

    if not frames:
        return pd.DataFrame(columns=["date", "code", "open", "high", "low", "close", "volume"])
    panel = pd.concat(frames, ignore_index=True).sort_values(["date", "code"]).reset_index(drop=True)
    if cache_dir is not None:
        ParquetDataStore(cache_dir).save(f"akshare_{s_fmt}_{e_fmt}", panel)
    return panel


def load_tushare_daily(
    codes: list[str],
    start_date: str,
    end_date: str,
    *,
    token: str | None = None,
    cache_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Fetch A-share daily bars via Tushare Pro using the user's own token.

    Set ``TUSHARE_TOKEN`` in the environment or pass ``token=...`` directly.
    """
    try:
        import tushare as ts
    except ImportError as exc:
        raise ImportError("Install tushare first: pip install 'ashare-bt[tushare]'") from exc

    tok = token or os.environ.get("TUSHARE_TOKEN", "")
    if not tok:
        raise ValueError("Tushare token required: set TUSHARE_TOKEN env var or pass token=...")

    pro = ts.pro_api(tok)
    s_fmt = start_date.replace("-", "")
    e_fmt = end_date.replace("-", "")
    frames: list[pd.DataFrame] = []
    for ts_code in codes:
        df = pro.daily(ts_code=ts_code, start_date=s_fmt, end_date=e_fmt)
        if df is None or df.empty:
            continue
        out = pd.DataFrame(
            {
                "date": pd.to_datetime(df["trade_date"]),
                "code": df["ts_code"].astype(str),
                "open": df["open"].astype(float),
                "high": df["high"].astype(float),
                "low": df["low"].astype(float),
                "close": df["close"].astype(float),
                "pre_close": df["pre_close"].astype(float),
                "volume": df["vol"].astype(float),
            }
        )
        frames.append(out)

    if not frames:
        return pd.DataFrame(
            columns=["date", "code", "open", "high", "low", "close", "pre_close", "volume"]
        )
    panel = pd.concat(frames, ignore_index=True).sort_values(["date", "code"]).reset_index(drop=True)
    if cache_dir is not None:
        ParquetDataStore(cache_dir).save(f"tushare_{s_fmt}_{e_fmt}", panel)
    return panel


def generate_sample_market(
    n_stocks: int = 40,
    n_days: int = 500,
    start_date: str = "2022-01-04",
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    """Generate a realistic synthetic A-share market panel for offline demos & tests.

    Includes Main-board, ChiNext, STAR, and ST stocks, realistic overnight gaps,
    occasional limit-up / limit-down days, and random suspensions.
    Returns ``(bars_df, benchmark_nav)``.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start_date, periods=n_days)

    codes: list[str] = []
    is_st_map: dict[str, bool] = {}
    limits: dict[str, float] = {}
    for i in range(n_stocks):
        if i < int(n_stocks * 0.65):
            code = f"{600000 + i:06d}.SH"
            st = i % 11 == 0
            lim = 0.05 if st else 0.10
        elif i < int(n_stocks * 0.85):
            code = f"{300000 + i:06d}.SZ"
            st = False
            lim = 0.20
        else:
            code = f"{688000 + i:06d}.SH"
            st = False
            lim = 0.20
        codes.append(code)
        is_st_map[code] = st
        limits[code] = lim

    # Common market factor + stock-specific dynamics with mild short-term reversal
    mkt_ret = rng.normal(0.0002, 0.011, size=n_days)
    bench_nav = pd.Series(np.cumprod(1.0 + mkt_ret), index=dates, name="benchmark")

    rows: list[dict] = []
    for idx, code in enumerate(codes):
        lim = limits[code]
        beta = rng.uniform(0.7, 1.3)
        price = float(rng.uniform(8.0, 60.0))
        prev_ret = 0.0
        for t, d in enumerate(dates):
            # ~1.5% probability of suspension (except first day)
            if t > 0 and rng.random() < 0.015:
                continue
            pre_close = price
            # Mild overnight gap + intraday shock, clipped to board price limits
            raw_open_ret = rng.normal(0.0, 0.009) + 0.3 * mkt_ret[t]
            # Occasional limit-up / limit-down event (~2%)
            u = rng.random()
            if u < 0.012:
                raw_open_ret = lim
            elif u < 0.022:
                raw_open_ret = -lim
            open_ret = float(np.clip(raw_open_ret, -lim, lim))
            open_px = round(pre_close * (1.0 + open_ret), 2)

            # Mild short-term reversal in close return
            idio = rng.normal(-0.08 * prev_ret, 0.018)
            raw_close_ret = open_ret + 0.7 * beta * mkt_ret[t] + idio
            close_ret = float(np.clip(raw_close_ret, -lim, lim))
            close_px = max(0.5, round(pre_close * (1.0 + close_ret), 2))

            high_px = max(open_px, close_px) * (1.0 + float(rng.uniform(0.0, 0.015)))
            low_px = min(open_px, close_px) * (1.0 - float(rng.uniform(0.0, 0.015)))

            rows.append(
                {
                    "date": d,
                    "code": code,
                    "open": open_px,
                    "high": round(high_px, 2),
                    "low": round(max(0.5, low_px), 2),
                    "close": close_px,
                    "pre_close": pre_close if t > 0 else float("nan"),
                    "volume": float(rng.integers(2_000, 80_000)),
                    "is_st": is_st_map[code],
                    "industry": f"IND_{idx % 5}",
                    "total_mv": float(rng.uniform(3e9, 1e11)),
                }
            )
            prev_ret = close_px / pre_close - 1.0
            price = close_px

    bars = pd.DataFrame(rows).sort_values(["date", "code"]).reset_index(drop=True)
    return bars, bench_nav
