"""A-share board and date-aware trading rules.

Models the key institutional rules of China's A-share market:
- Main board: ±10%; Main board ST: ±5%
- ChiNext (300/301): ±10% before 2020-08-24 registration reform, ±20% from 2020-08-24 onward
  (including ChiNext ST); first 5 trading days of IPO have no price limit after reform
- STAR Market (688/689): ±20%; first 5 trading days of IPO have no price limit
- Beijing Stock Exchange (4xx/8xx/920): ±30%; first trading day of IPO has no price limit
- Delisting consolidation first day: no price limit
- Minimum buy lot: STAR (200 min, step 1), BSE (100 min, step 1), Main/ChiNext (100 min, step 100)
- Sell-side stamp duty: 0.10% before 2023-08-28, halved to 0.05% from 2023-08-28 onward
"""

from __future__ import annotations

from datetime import date as _date

import pandas as pd

from ashare_bt.config import CostConfig, RuleConfig

CHINEXT_REFORM = _date(2020, 8, 24)
STAR_OPEN = _date(2019, 7, 22)
STAMP_TAX_CUT = _date(2023, 8, 28)
IPO_FREE_DAYS = 5


def _as_date(d) -> _date:
    if isinstance(d, _date) and not isinstance(d, pd.Timestamp):
        return d
    return pd.Timestamp(d).date()


def board_of(code: str) -> str:
    """Return market board identifier: ``bse`` | ``star`` | ``chinext`` | ``main``."""
    raw = str(code).split(".")[0]
    if raw.startswith(("4", "8", "920")):
        return "bse"
    if raw.startswith(("688", "689")):
        return "star"
    if raw.startswith(("300", "301")):
        return "chinext"
    return "main"


def price_limit_on(
    code: str,
    is_st: bool = False,
    trade_date=None,
    *,
    days_since_ipo: int | None = None,
    delist_first_day: bool = False,
    rules: RuleConfig | None = None,
) -> float | None:
    """Return daily price limit ratio for ``code`` on ``trade_date``.

    Returns ``None`` when no price limit applies (e.g. IPO window or first day of
    delisting consolidation).
    """
    cfg = rules or RuleConfig()
    board = board_of(code)

    if delist_first_day:
        return None

    if trade_date is not None and cfg.use_date_aware_rules:
        d = _as_date(trade_date)
        if days_since_ipo is not None:
            if board == "bse" and days_since_ipo == 0:
                return None
            if board == "star" and d >= STAR_OPEN and days_since_ipo < IPO_FREE_DAYS:
                return None
            if board == "chinext" and d >= CHINEXT_REFORM and days_since_ipo < IPO_FREE_DAYS:
                return None
        if board == "bse":
            return cfg.limit_bse
        if board == "star":
            return cfg.limit_star_chinext
        if board == "chinext":
            if d < CHINEXT_REFORM:
                return cfg.limit_st if is_st else cfg.limit_main
            return cfg.limit_star_chinext
        return cfg.limit_st if is_st else cfg.limit_main

    if board == "bse":
        return cfg.limit_bse
    if board in {"star", "chinext"}:
        return cfg.limit_star_chinext
    return cfg.limit_st if is_st else cfg.limit_main


def stamp_tax_on(trade_date=None, costs: CostConfig | None = None) -> float:
    """Return sell-side stamp duty rate on ``trade_date``."""
    cfg = costs or CostConfig()
    if trade_date is not None and cfg.use_date_aware_stamp_tax:
        return cfg.stamp_tax_after_cut if _as_date(trade_date) >= STAMP_TAX_CUT else cfg.stamp_tax_before_cut
    return cfg.stamp_tax_before_cut


def buy_lot(code: str) -> tuple[int, int]:
    """Return ``(min_shares, increment_step)`` for buy orders on ``code``'s board."""
    board = board_of(code)
    if board == "star":
        return 200, 1
    if board == "bse":
        return 100, 1
    return 100, 100


def buyable_shares(
    code: str,
    budget: float,
    exec_price: float,
    commission: float,
    *,
    enforce_lot_size: bool = True,
) -> int:
    """Compute maximum affordable share count respecting board lot rules."""
    if budget <= 0 or exec_price <= 0:
        return 0
    unit_cost = exec_price * (1.0 + commission)
    affordable = int(budget // unit_cost)
    if not enforce_lot_size:
        return max(affordable, 0)
    min_lot, step = buy_lot(code)
    if affordable < min_lot:
        return 0
    if step == 1:
        return affordable
    return (affordable // step) * step
