"""Order executability checks and bilateral transaction cost model."""

from __future__ import annotations

import numpy as np

from ashare_bt.config import CostConfig, RuleConfig
from ashare_bt.rules import price_limit_on, stamp_tax_on


def _to_float_or_nan(value) -> float:
    try:
        return float(value) if value is not None else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def check_order_executable(
    side: str,
    price: float,
    prev_close: float | None,
    code: str,
    *,
    is_st: bool = False,
    suspended: bool = False,
    trade_date=None,
    days_since_ipo: int | None = None,
    delist_first_day: bool = False,
    exchange_limit: dict | None = None,
    rules: RuleConfig | None = None,
) -> tuple[bool, str | None]:
    """Check whether an order is executable on ``trade_date``.

    Returns ``(True, None)`` if executable, otherwise ``(False, reason)`` where
    ``reason`` is one of: ``suspended``, ``no_prev_close``, ``limit_up_buy``,
    ``limit_down_sell``.
    """
    if suspended or price is None or np.isnan(price) or price <= 0:
        return False, "suspended"

    cfg = rules or RuleConfig()
    if not cfg.enforce_price_limits:
        return True, None

    if exchange_limit is not None:
        up = _to_float_or_nan(exchange_limit.get("up_limit"))
        down = _to_float_or_nan(exchange_limit.get("down_limit"))
        pre = _to_float_or_nan(exchange_limit.get("pre_close"))
        if np.isnan(up) and np.isnan(down):
            return (True, None) if (np.isfinite(pre) and pre > 0) else (False, "no_prev_close")
        if side == "buy" and (np.isnan(up) or price >= up - 1e-6):
            return False, "limit_up_buy"
        if side == "sell" and (np.isnan(down) or price <= down + 1e-6):
            return False, "limit_down_sell"
        return True, None

    if prev_close is None or np.isnan(prev_close) or prev_close <= 0:
        return False, "no_prev_close"

    limit = price_limit_on(
        code,
        is_st=is_st,
        trade_date=trade_date,
        days_since_ipo=days_since_ipo,
        delist_first_day=delist_first_day,
        rules=cfg,
    )
    if limit is None:
        return True, None

    change = price / prev_close - 1.0
    if side == "buy" and change >= limit - 1e-6:
        return False, "limit_up_buy"
    if side == "sell" and change <= -limit + 1e-6:
        return False, "limit_down_sell"
    return True, None


class AShareCommission:
    """Bilateral A-share transaction cost and slippage model."""

    def __init__(self, costs: CostConfig | None = None):
        self.costs = costs or CostConfig()

    def cost(self, side: str, price: float, shares: int, trade_date=None) -> float:
        """Compute cash fee (commission + sell-side stamp duty, excluding slippage)."""
        notional = abs(price * shares)
        fee = notional * self.costs.commission
        if side == "sell":
            fee += notional * stamp_tax_on(trade_date, self.costs)
        return fee

    def exec_price(self, side: str, price: float) -> float:
        """Apply one-way slippage: buy higher, sell lower."""
        if side == "buy":
            return price * (1.0 + self.costs.slippage)
        return price * (1.0 - self.costs.slippage)
