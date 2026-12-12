"""Look-ahead-free event-driven A-share backtest engine."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ashare_bt.config import BacktestConfig
from ashare_bt.constraints import AShareCommission, check_order_executable
from ashare_bt.metrics import performance_report
from ashare_bt.rules import buyable_shares


@dataclass
class BacktestResult:
    """Structured output returned by :meth:`BacktestEngine.run`."""

    nav: pd.Series
    trades: pd.DataFrame
    rejections: pd.DataFrame
    daily_state: pd.DataFrame
    config: BacktestConfig

    def summary(
        self,
        benchmark_nav: pd.Series | None = None,
        *,
        rf: float = 0.02,
        n_trials: int | None = None,
    ) -> dict:
        """Compute performance, turnover, and rejection summary dictionary."""
        rep = performance_report(self.nav, benchmark_nav=benchmark_nav, rf=rf, n_trials=n_trials)
        avg_equity = float(self.nav.mean()) if len(self.nav) > 0 else float("nan")
        trade_value = (
            float((self.trades["shares"].abs() * self.trades["price"]).sum())
            if not self.trades.empty
            else 0.0
        )
        total_cost = float(self.trades["cost"].sum()) if not self.trades.empty else 0.0
        n_years = len(self.nav) / 252.0 if len(self.nav) > 0 else float("nan")
        turnover = (trade_value / 2.0) / avg_equity if avg_equity > 0 else float("nan")
        rep["trade_count"] = int(len(self.trades))
        rep["rejection_count"] = int(len(self.rejections))
        rep["rejection_breakdown"] = (
            self.rejections["reason"].value_counts().to_dict()
            if not self.rejections.empty
            else {}
        )
        rep["total_cost"] = total_cost
        rep["annual_turnover"] = float(turnover / n_years) if n_years and n_years > 0 else float("nan")
        return rep

    def plot(
        self,
        benchmark_nav: pd.Series | None = None,
        *,
        title: str = "A 股策略回测净值与动态回撤",
        save_path: str | None = None,
    ):
        """Plot cumulative NAV and drawdown (requires ``ashare-bt[viz]``)."""
        from ashare_bt.plotting import plot_nav_drawdown

        return plot_nav_drawdown(self, benchmark_nav=benchmark_nav, title=title, save_path=save_path)


class BacktestEngine:
    """Event-driven daily backtest engine with realistic A-share rules.

    Parameters
    ----------
    target_weights:
        DataFrame with columns ``(date, code, weight)`` representing target
        portfolio weights generated at the close of each signal date.
    bars:
        Daily OHLC bar DataFrame with columns ``(date, code, close)`` and
        optional ``open``, ``pre_close``, ``is_st``, ``up_limit``, ``down_limit``,
        ``days_since_ipo``, ``delist_first_day``.
    config:
        :class:`~ashare_bt.config.BacktestConfig`. Defaults to
        :meth:`BacktestConfig.realistic`.
    st_codes:
        Optional static set/iterable of ST stock codes used only when ``bars``
        does not carry a time-varying ``is_st`` column.
    """

    def __init__(
        self,
        target_weights: pd.DataFrame,
        bars: pd.DataFrame,
        config: BacktestConfig | None = None,
        *,
        st_codes: set[str] | None = None,
    ):
        self.target_weights = target_weights.copy()
        self.bars = bars.copy()
        self.config = config or BacktestConfig.realistic()
        self.st_codes = set(st_codes) if st_codes else set()

    def _prepare_bars(self) -> tuple[pd.DatetimeIndex, dict]:
        required = {"date", "code", "close"}
        missing = required - set(self.bars.columns)
        if missing:
            raise ValueError(f"bars missing required columns: {sorted(missing)}")

        df = self.bars.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df["code"] = df["code"].astype(str)
        df = df.sort_values(["code", "date"]).drop_duplicates(subset=["date", "code"], keep="last")

        if "open" not in df.columns:
            df["open"] = df["close"]
        if "pre_close" not in df.columns:
            df["pre_close"] = df.groupby("code")["close"].shift(1)

        cal_dates = pd.DatetimeIndex(sorted(df["date"].unique()))
        has_is_st = "is_st" in df.columns
        has_limits = {"up_limit", "down_limit"}.issubset(df.columns)
        has_ipo = "days_since_ipo" in df.columns
        has_delist = "delist_first_day" in df.columns

        bars_by_date: dict[pd.Timestamp, dict[str, dict]] = {}
        for d, grp in df.groupby("date", sort=True):
            day_map: dict[str, dict] = {}
            for row in grp.itertuples(index=False):
                code = row.code
                open_px = row.open if pd.notna(row.open) and row.open > 0 else row.close
                rec = {
                    "open": float(open_px),
                    "close": float(row.close),
                    "pre_close": float(row.pre_close) if pd.notna(row.pre_close) else float("nan"),
                    "is_st": bool(getattr(row, "is_st")) if has_is_st else (code in self.st_codes),
                    "days_since_ipo": int(getattr(row, "days_since_ipo"))
                    if has_ipo and pd.notna(getattr(row, "days_since_ipo"))
                    else None,
                    "delist_first_day": bool(getattr(row, "delist_first_day")) if has_delist else False,
                    "exchange_limit": (
                        {
                            "up_limit": getattr(row, "up_limit"),
                            "down_limit": getattr(row, "down_limit"),
                            "pre_close": row.pre_close,
                        }
                        if has_limits
                        else None
                    ),
                }
                day_map[code] = rec
            bars_by_date[d] = day_map
        return cal_dates, bars_by_date

    def _schedule_signals(self, cal_dates: pd.DatetimeIndex) -> dict[pd.Timestamp, list[tuple[pd.Timestamp, dict[str, float]]]]:
        required = {"date", "code", "weight"}
        missing = required - set(self.target_weights.columns)
        if missing:
            raise ValueError(f"target_weights missing required columns: {sorted(missing)}")

        tw = self.target_weights.copy()
        tw["date"] = pd.to_datetime(tw["date"]).dt.normalize()
        tw["code"] = tw["code"].astype(str)

        schedule: dict[pd.Timestamp, list[tuple[pd.Timestamp, dict[str, float]]]] = {}
        for sig_d, grp in tw.groupby("date", sort=True):
            weights = {str(r.code): float(r.weight) for r in grp.itertuples(index=False) if float(r.weight) >= 0}
            if self.config.execution_timing == "same_close":
                idx = cal_dates.searchsorted(sig_d, side="left")
                if idx >= len(cal_dates):
                    continue
                exec_d = cal_dates[idx]
            else:
                # Signal generated after sig_d close -> executes on first trading day strictly after sig_d
                idx = cal_dates.searchsorted(sig_d, side="right")
                if idx >= len(cal_dates):
                    continue
                exec_d = cal_dates[idx]
            schedule.setdefault(exec_d, []).append((sig_d, weights))
        return schedule

    def run(self) -> BacktestResult:
        """Execute event-driven simulation across all trading dates."""
        cal_dates, bars_by_date = self._prepare_bars()
        if len(cal_dates) == 0:
            raise ValueError("bars is empty")

        schedule = self._schedule_signals(cal_dates)
        comm = AShareCommission(self.config.costs)
        rules = self.config.rules
        use_open = self.config.execution_timing == "next_open"

        cash = float(self.config.initial_cash)
        holdings: dict[str, int] = {}
        last_close: dict[str, float] = {}

        trades: list[dict] = []
        rejections: list[dict] = []
        daily_state: list[dict] = []

        for d in cal_dates:
            day_bars = bars_by_date.get(d, {})
            frozen: dict[str, int] = {}

            # Update reference prices for active bars before valuation/rebalancing
            # (exec uses open when next_open, close when same_close)
            if d in schedule:
                for sig_d, target in schedule[d]:
                    # Estimate portfolio equity at execution time
                    est_equity = cash
                    for code, qty in holdings.items():
                        bar = day_bars.get(code)
                        if bar is not None:
                            px = bar["open"] if use_open else bar["close"]
                        else:
                            px = last_close.get(code, 0.0)
                        est_equity += qty * px

                    # 1. Sells first (including exits for codes omitted from target)
                    sell_codes = sorted(set(holdings.keys()))
                    for code in sell_codes:
                        cur_qty = holdings.get(code, 0)
                        if cur_qty <= 0:
                            continue
                        w = target.get(code, 0.0)
                        bar = day_bars.get(code)
                        if bar is None:
                            if w == 0.0:
                                rejections.append(
                                    {"date": d, "signal_date": sig_d, "code": code, "side": "sell", "reason": "suspended"}
                                )
                            continue

                        ref_px = bar["open"] if use_open else bar["close"]
                        target_val = est_equity * w
                        cur_val = cur_qty * ref_px
                        if w > 0.0 and cur_val <= target_val:
                            continue

                        sell_qty = cur_qty if w == 0.0 else int((cur_val - target_val) // ref_px)
                        if sell_qty <= 0:
                            continue

                        # Enforce T+1: cannot sell shares bought earlier on the same day
                        avail_qty = cur_qty - frozen.get(code, 0) if rules.enforce_t1 else cur_qty
                        if avail_qty <= 0:
                            rejections.append(
                                {"date": d, "signal_date": sig_d, "code": code, "side": "sell", "reason": "t1_frozen"}
                            )
                            continue
                        sell_qty = min(sell_qty, avail_qty)

                        ok, reason = check_order_executable(
                            "sell",
                            ref_px,
                            bar["pre_close"],
                            code,
                            is_st=bar["is_st"],
                            trade_date=d,
                            days_since_ipo=bar["days_since_ipo"],
                            delist_first_day=bar["delist_first_day"],
                            exchange_limit=bar["exchange_limit"],
                            rules=rules,
                        )
                        if not ok:
                            rejections.append(
                                {"date": d, "signal_date": sig_d, "code": code, "side": "sell", "reason": reason}
                            )
                            continue

                        exec_px = comm.exec_price("sell", ref_px)
                        fee = comm.cost("sell", exec_px, sell_qty, trade_date=d)
                        cash += sell_qty * exec_px - fee
                        new_qty = cur_qty - sell_qty
                        if new_qty == 0:
                            holdings.pop(code, None)
                        else:
                            holdings[code] = new_qty
                        trades.append(
                            {
                                "date": d,
                                "signal_date": sig_d,
                                "code": code,
                                "side": "sell",
                                "shares": int(sell_qty),
                                "price": float(exec_px),
                                "cost": float(fee),
                            }
                        )

                    # 2. Buys next
                    buy_codes = sorted(code for code, w in target.items() if w > 0.0)
                    for code in buy_codes:
                        w = target[code]
                        bar = day_bars.get(code)
                        if bar is None:
                            rejections.append(
                                {"date": d, "signal_date": sig_d, "code": code, "side": "buy", "reason": "suspended"}
                            )
                            continue

                        ref_px = bar["open"] if use_open else bar["close"]
                        cur_qty = holdings.get(code, 0)
                        deficit = est_equity * w - cur_qty * ref_px
                        if deficit <= 0:
                            continue

                        budget = min(deficit, cash)
                        exec_px = comm.exec_price("buy", ref_px)
                        buy_qty = buyable_shares(
                            code,
                            budget,
                            exec_px,
                            self.config.costs.commission,
                            enforce_lot_size=rules.enforce_lot_size,
                        )
                        if buy_qty <= 0:
                            rejections.append(
                                {"date": d, "signal_date": sig_d, "code": code, "side": "buy", "reason": "cash_or_lot"}
                            )
                            continue

                        ok, reason = check_order_executable(
                            "buy",
                            ref_px,
                            bar["pre_close"],
                            code,
                            is_st=bar["is_st"],
                            trade_date=d,
                            days_since_ipo=bar["days_since_ipo"],
                            delist_first_day=bar["delist_first_day"],
                            exchange_limit=bar["exchange_limit"],
                            rules=rules,
                        )
                        if not ok:
                            rejections.append(
                                {"date": d, "signal_date": sig_d, "code": code, "side": "buy", "reason": reason}
                            )
                            continue

                        fee = comm.cost("buy", exec_px, buy_qty, trade_date=d)
                        total_outflow = buy_qty * exec_px + fee
                        if total_outflow > cash + 1e-8:
                            rejections.append(
                                {"date": d, "signal_date": sig_d, "code": code, "side": "buy", "reason": "cash_or_lot"}
                            )
                            continue

                        cash -= total_outflow
                        holdings[code] = cur_qty + buy_qty
                        if rules.enforce_t1:
                            frozen[code] = frozen.get(code, 0) + buy_qty
                        trades.append(
                            {
                                "date": d,
                                "signal_date": sig_d,
                                "code": code,
                                "side": "buy",
                                "shares": int(buy_qty),
                                "price": float(exec_px),
                                "cost": float(fee),
                            }
                        )

            # End-of-day mark-to-market using close prices (suspended carry forward)
            for code, bar in day_bars.items():
                last_close[code] = bar["close"]

            if self.config.cash_yield > 0:
                cash *= 1.0 + self.config.cash_yield / 252.0

            mkt_val = sum(qty * last_close.get(code, 0.0) for code, qty in holdings.items())
            total_val = cash + mkt_val
            daily_state.append(
                {
                    "date": d,
                    "cash": float(cash),
                    "market_value": float(mkt_val),
                    "total": float(total_val),
                    "exposure": float(mkt_val / total_val) if total_val > 0 else 0.0,
                    "positions": int(len(holdings)),
                }
            )

        state_df = pd.DataFrame(daily_state)
        nav = pd.Series(state_df["total"].to_numpy(), index=pd.DatetimeIndex(state_df["date"]), name="nav")
        trades_df = pd.DataFrame(
            trades, columns=["date", "signal_date", "code", "side", "shares", "price", "cost"]
        )
        rej_df = pd.DataFrame(rejections, columns=["date", "signal_date", "code", "side", "reason"])
        return BacktestResult(
            nav=nav,
            trades=trades_df,
            rejections=rej_df,
            daily_state=state_df,
            config=self.config,
        )
