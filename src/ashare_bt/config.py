"""Configuration dataclasses for ashare-bt (explicit, zero global state)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class CostConfig:
    """A-share bilateral trading cost parameters.

    Attributes:
        commission: Bilateral brokerage commission rate (default 0.03%).
        stamp_tax_before_cut: Sell-side stamp duty prior to 2023-08-28 (0.10%).
        stamp_tax_after_cut: Sell-side stamp duty from 2023-08-28 onward (0.05%).
        use_date_aware_stamp_tax: If True, automatically switches stamp tax on
            2023-08-28 based on execution date; if False, always uses
            ``stamp_tax_before_cut``.
        slippage: One-way price slippage applied to execution price (default 0.20%).
    """

    commission: float = 0.0003
    stamp_tax_before_cut: float = 0.001
    stamp_tax_after_cut: float = 0.0005
    use_date_aware_stamp_tax: bool = True
    slippage: float = 0.002


@dataclass(frozen=True)
class RuleConfig:
    """A-share market rule parameters."""

    limit_main: float = 0.10
    limit_st: float = 0.05
    limit_star_chinext: float = 0.20
    limit_bse: float = 0.30
    enforce_t1: bool = True
    enforce_price_limits: bool = True
    enforce_lot_size: bool = True
    use_date_aware_rules: bool = True


@dataclass(frozen=True)
class BacktestConfig:
    """Top-level configuration for :class:`ashare_bt.BacktestEngine`.

    Set ``execution_timing="next_open"`` (default) for realistic look-ahead-free
    T+1 open matching, or ``execution_timing="same_close"`` together with
    ``BacktestConfig.naive()`` to quantify look-ahead and friction bias in A/B
    experiments.
    """

    initial_cash: float = 1_000_000.0
    cash_yield: float = 0.0
    execution_timing: str = "next_open"  # "next_open" | "same_close"
    costs: CostConfig = field(default_factory=CostConfig)
    rules: RuleConfig = field(default_factory=RuleConfig)

    def __post_init__(self) -> None:
        if self.initial_cash <= 0:
            raise ValueError(f"initial_cash must be positive, got {self.initial_cash}")
        if self.cash_yield < 0:
            raise ValueError(f"cash_yield must be non-negative, got {self.cash_yield}")
        if self.execution_timing not in {"next_open", "same_close"}:
            raise ValueError(
                f"execution_timing must be 'next_open' or 'same_close', got {self.execution_timing!r}"
            )

    @classmethod
    def realistic(cls, initial_cash: float = 1_000_000.0, cash_yield: float = 0.0) -> "BacktestConfig":
        """Default honest A-share backtest configuration."""
        return cls(initial_cash=initial_cash, cash_yield=cash_yield)

    @classmethod
    def naive(cls, initial_cash: float = 1_000_000.0) -> "BacktestConfig":
        """Frictionless same-close backtest for A/B bias benchmarking only."""
        return cls(
            initial_cash=initial_cash,
            cash_yield=0.0,
            execution_timing="same_close",
            costs=CostConfig(
                commission=0.0,
                stamp_tax_before_cut=0.0,
                stamp_tax_after_cut=0.0,
                use_date_aware_stamp_tax=False,
                slippage=0.0,
            ),
            rules=RuleConfig(
                enforce_t1=False,
                enforce_price_limits=False,
                enforce_lot_size=False,
                use_date_aware_rules=False,
            ),
        )
