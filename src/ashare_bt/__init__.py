"""ashare-bt: Honest, look-ahead-free A-share event-driven backtest engine."""

from ashare_bt.config import BacktestConfig, CostConfig, RuleConfig
from ashare_bt.constraints import AShareCommission, check_order_executable
from ashare_bt.data import (
    ParquetDataStore,
    generate_sample_market,
    load_akshare_daily,
    load_tushare_daily,
)
from ashare_bt.engine import BacktestEngine, BacktestResult
from ashare_bt.factors import (
    FactorTester,
    neutralize,
    preprocess_factor,
    winsorize_mad,
    zscore,
)
from ashare_bt.metrics import (
    annual_return,
    annual_volatility,
    calmar_ratio,
    deflated_sharpe,
    hac_icir_sensitivity,
    hac_mean_tstat,
    information_ratio,
    max_drawdown,
    monthly_win_rate,
    performance_report,
    sharpe_ratio,
)
from ashare_bt.plotting import (
    plot_ab_comparison,
    plot_deflated_sharpe,
    plot_nav_drawdown,
    plot_quintile_returns,
)
from ashare_bt.portfolio import (
    align_pit_financial,
    build_top_n_weights,
    combine_factors,
    equal_weight,
    ic_weight,
    max_icir_weight,
)
from ashare_bt.rules import board_of, buy_lot, buyable_shares, price_limit_on, stamp_tax_on

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "AShareCommission",
    "BacktestConfig",
    "BacktestEngine",
    "BacktestResult",
    "CostConfig",
    "FactorTester",
    "ParquetDataStore",
    "RuleConfig",
    "align_pit_financial",
    "annual_return",
    "annual_volatility",
    "board_of",
    "build_top_n_weights",
    "buy_lot",
    "buyable_shares",
    "calmar_ratio",
    "check_order_executable",
    "combine_factors",
    "deflated_sharpe",
    "equal_weight",
    "generate_sample_market",
    "hac_icir_sensitivity",
    "hac_mean_tstat",
    "ic_weight",
    "information_ratio",
    "load_akshare_daily",
    "load_tushare_daily",
    "max_drawdown",
    "max_icir_weight",
    "monthly_win_rate",
    "neutralize",
    "performance_report",
    "plot_ab_comparison",
    "plot_deflated_sharpe",
    "plot_nav_drawdown",
    "plot_quintile_returns",
    "preprocess_factor",
    "price_limit_on",
    "sharpe_ratio",
    "stamp_tax_on",
    "winsorize_mad",
    "zscore",
]
