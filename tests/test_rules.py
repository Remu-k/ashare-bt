"""Unit tests for A-share board classification, price limits, stamp duty, and lot rules."""

from __future__ import annotations

import pytest

from ashare_bt.config import CostConfig, RuleConfig
from ashare_bt.constraints import AShareCommission, check_order_executable
from ashare_bt.rules import board_of, buy_lot, buyable_shares, price_limit_on, stamp_tax_on


def test_board_classification():
    assert board_of("600519.SH") == "main"
    assert board_of("000001.SZ") == "main"
    assert board_of("300750.SZ") == "chinext"
    assert board_of("301001.SZ") == "chinext"
    assert board_of("688981.SH") == "star"
    assert board_of("830799.BJ") == "bse"
    assert board_of("920001.BJ") == "bse"


def test_date_aware_price_limits():
    # Main & ST
    assert price_limit_on("600000.SH", is_st=False, trade_date="2024-01-05") == pytest.approx(0.10)
    assert price_limit_on("600000.SH", is_st=True, trade_date="2024-01-05") == pytest.approx(0.05)
    # ChiNext reform on 2020-08-24
    assert price_limit_on("300750.SZ", is_st=False, trade_date="2020-08-21") == pytest.approx(0.10)
    assert price_limit_on("300750.SZ", is_st=True, trade_date="2020-08-21") == pytest.approx(0.05)
    assert price_limit_on("300750.SZ", is_st=False, trade_date="2020-08-24") == pytest.approx(0.20)
    assert price_limit_on("300750.SZ", is_st=True, trade_date="2020-08-24") == pytest.approx(0.20)
    # STAR & BSE
    assert price_limit_on("688001.SH", trade_date="2024-01-05") == pytest.approx(0.20)
    assert price_limit_on("830799.BJ", trade_date="2024-01-05") == pytest.approx(0.30)
    # IPO windows & delisting first day
    assert price_limit_on("688001.SH", trade_date="2024-01-05", days_since_ipo=0) is None
    assert price_limit_on("688001.SH", trade_date="2024-01-05", days_since_ipo=4) is None
    assert price_limit_on("688001.SH", trade_date="2024-01-05", days_since_ipo=5) == pytest.approx(0.20)
    assert price_limit_on("830799.BJ", trade_date="2024-01-05", days_since_ipo=0) is None
    assert price_limit_on("830799.BJ", trade_date="2024-01-05", days_since_ipo=1) == pytest.approx(0.30)
    assert price_limit_on("600000.SH", trade_date="2024-01-05", delist_first_day=True) is None


def test_date_aware_stamp_tax_cutover():
    assert stamp_tax_on("2023-08-25") == pytest.approx(0.001)
    assert stamp_tax_on("2023-08-28") == pytest.approx(0.0005)
    comm = AShareCommission(CostConfig(commission=0.0003))
    # Buy never pays stamp duty
    assert comm.cost("buy", 10.0, 1000, trade_date="2023-08-25") == pytest.approx(3.0)
    # Sell pays 0.1% before cut, 0.05% after cut
    assert comm.cost("sell", 10.0, 1000, trade_date="2023-08-25") == pytest.approx(13.0)
    assert comm.cost("sell", 10.0, 1000, trade_date="2023-08-28") == pytest.approx(8.0)


def test_board_buy_lots():
    assert buy_lot("600000.SH") == (100, 100)
    assert buy_lot("300001.SZ") == (100, 100)
    assert buy_lot("688001.SH") == (200, 1)
    assert buy_lot("830799.BJ") == (100, 1)

    assert buyable_shares("600000.SH", 2500.0, 10.0, 0.0) == 200
    assert buyable_shares("688001.SH", 1990.0, 10.0, 0.0) == 0
    assert buyable_shares("688001.SH", 2150.0, 10.0, 0.0) == 215
    assert buyable_shares("830799.BJ", 1230.0, 10.0, 0.0) == 123


def test_check_order_executable_reasons():
    ok, r = check_order_executable("buy", 11.0, 10.0, "600000.SH", trade_date="2024-01-05")
    assert not ok and r == "limit_up_buy"

    ok, r = check_order_executable("sell", 9.0, 10.0, "600000.SH", trade_date="2024-01-05")
    assert not ok and r == "limit_down_sell"

    ok, r = check_order_executable("buy", 10.5, 10.0, "600000.SH", is_st=True, trade_date="2024-01-05")
    assert not ok and r == "limit_up_buy"

    ok, r = check_order_executable("buy", 10.5, None, "600000.SH", trade_date="2024-01-05")
    assert not ok and r == "no_prev_close"

    ok, r = check_order_executable("buy", 10.5, 10.0, "600000.SH", suspended=True)
    assert not ok and r == "suspended"

    ok, r = check_order_executable(
        "buy", 11.0, 10.0, "600000.SH", rules=RuleConfig(enforce_price_limits=False)
    )
    assert ok and r is None
