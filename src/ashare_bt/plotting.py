"""Publication-grade 1080p visualization helpers for ashare-bt.

Requires the optional ``viz`` extra (``pip install 'ashare-bt[viz]'``).
Automatically selects available CJK fonts across Windows, macOS, and Linux.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from ashare_bt.engine import BacktestResult

DEFAULT_WATERMARK = "ashare-bt · 仅供量化方法学习研究，不构成投资建议"
CJK_FONT_CANDIDATES = [
    "Microsoft YaHei",
    "SimHei",
    "PingFang SC",
    "Hiragino Sans GB",
    "Noto Sans CJK SC",
    "WenQuanYi Micro Hei",
    "DejaVu Sans",
]


def _import_pyplot():
    try:
        import matplotlib
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "Plotting requires matplotlib. Install via: pip install 'ashare-bt[viz]'"
        ) from exc

    matplotlib.rcParams["font.sans-serif"] = CJK_FONT_CANDIDATES
    matplotlib.rcParams["axes.unicode_minus"] = False
    return plt


def _finalize(fig: "Figure", save_path: str | Path | None, watermark: str | None) -> "Figure":
    if watermark:
        fig.text(0.99, 0.01, watermark, ha="right", va="bottom", fontsize=9, color="#666666")
    fig.tight_layout(rect=(0.0, 0.025, 1.0, 1.0))
    if save_path is not None:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=150)
    return fig


def plot_nav_drawdown(
    result: "BacktestResult",
    benchmark_nav: pd.Series | None = None,
    *,
    title: str = "A 股策略回测净值与动态回撤",
    save_path: str | Path | None = None,
    watermark: str | None = DEFAULT_WATERMARK,
) -> "Figure":
    """Plot cumulative NAV (top) and underwater drawdown curve (bottom)."""
    plt = _import_pyplot()
    summary = result.summary(benchmark_nav=benchmark_nav)
    nav_norm = result.nav / result.nav.iloc[0]
    dd = nav_norm / nav_norm.cummax() - 1.0

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12.8, 7.2), dpi=150, sharex=True, gridspec_kw={"height_ratios": [2.6, 1.0]}
    )
    ax1.plot(
        nav_norm.index,
        nav_norm.values,
        color="#1f77b4",
        linewidth=2.3,
        label=(
            f"策略净值 | 年化 {summary['annual_return']:+.1%} | "
            f"夏普 {summary['sharpe_ratio']:.2f} | 最大回撤 {summary['max_drawdown']:.1%}"
        ),
    )
    if benchmark_nav is not None and len(benchmark_nav) > 0:
        b = benchmark_nav.reindex(nav_norm.index).ffill().dropna()
        if len(b) > 0:
            b_norm = b / b.iloc[0]
            ax1.plot(
                b_norm.index,
                b_norm.values,
                color="#7f8c8d",
                linewidth=1.5,
                linestyle="--",
                label="对比基准",
            )
    ax1.set_title(title, fontsize=15, pad=12)
    ax1.set_ylabel("累计净值（起点 = 1.0）", fontsize=11.5)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper left", fontsize=10)

    ax2.fill_between(dd.index, dd.values * 100.0, 0.0, color="#e74c3c", alpha=0.30)
    ax2.plot(dd.index, dd.values * 100.0, color="#c0392b", linewidth=1.2)
    ax2.set_ylabel("回撤 (%)", fontsize=11)
    ax2.set_xlabel("交易日期", fontsize=11.5)
    ax2.grid(True, alpha=0.25)
    return _finalize(fig, save_path, watermark)


def plot_ab_comparison(
    naive_result: "BacktestResult",
    realistic_result: "BacktestResult",
    benchmark_nav: pd.Series | None = None,
    *,
    title: str = "理想回测 vs 真实 A 股规则回测（偏误量化对比）",
    naive_label: str = "理想回测（收盘成交/无约束/零成本）",
    realistic_label: str = "真实规则（次日开盘/T+1/涨跌停/双边成本）",
    save_path: str | Path | None = None,
    watermark: str | None = DEFAULT_WATERMARK,
) -> "Figure":
    """Plot side-by-side NAV curves comparing naive vs realistic backtest results."""
    plt = _import_pyplot()
    s_naive = naive_result.summary(benchmark_nav=benchmark_nav)
    s_real = realistic_result.summary(benchmark_nav=benchmark_nav)

    nav_naive = naive_result.nav / naive_result.nav.iloc[0]
    nav_real = realistic_result.nav / realistic_result.nav.iloc[0]
    gap = s_naive["annual_return"] - s_real["annual_return"]

    fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=150)
    ax.plot(
        nav_naive.index,
        nav_naive.values,
        color="#e74c3c",
        linewidth=2.2,
        linestyle="--",
        label=f"{naive_label} | 年化 {s_naive['annual_return']:+.1%}, 夏普 {s_naive['sharpe_ratio']:.2f}",
    )
    ax.plot(
        nav_real.index,
        nav_real.values,
        color="#1f77b4",
        linewidth=2.4,
        label=f"{realistic_label} | 年化 {s_real['annual_return']:+.1%}, 夏普 {s_real['sharpe_ratio']:.2f}",
    )
    ax.fill_between(
        nav_real.index,
        nav_real.values,
        nav_naive.reindex(nav_real.index).values,
        color="#e74c3c",
        alpha=0.08,
        label=f"虚高水分差（年化 {gap:+.1%}）",
    )
    if benchmark_nav is not None and len(benchmark_nav) > 0:
        b = benchmark_nav.reindex(nav_real.index).ffill().dropna()
        if len(b) > 0:
            ax.plot(
                b.index,
                (b / b.iloc[0]).values,
                color="#7f8c8d",
                linewidth=1.4,
                alpha=0.85,
                label="市场基准",
            )

    rej = s_real.get("rejection_breakdown") or {}
    if rej:
        y_lo, y_hi = ax.get_ylim()
        ax.set_ylim(y_lo - (y_hi - y_lo) * 0.11, y_hi)
        rej_str = " · ".join(f"{k}: {v}" for k, v in rej.items())
        ax.text(
            0.015,
            0.025,
            f"真实规则拒单明细：{rej_str}（累计交易成本 {s_real['total_cost']:,.0f} 元）",
            transform=ax.transAxes,
            fontsize=9.5,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8f9fa", "edgecolor": "#cbd5e1"},
        )

    ax.set_title(title, fontsize=15, pad=14)
    ax.set_ylabel("累计净值（起点 = 1.0）", fontsize=12)
    ax.set_xlabel("交易日期", fontsize=12)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=10)
    return _finalize(fig, save_path, watermark)


def plot_quintile_returns(
    layered_returns: pd.DataFrame,
    *,
    title: str = "因子分层检验（Q1 – Q5 组平均前向收益与多空净值）",
    save_path: str | Path | None = None,
    watermark: str | None = DEFAULT_WATERMARK,
) -> "Figure":
    """Plot mean quantile returns (left) and cumulative long-short spread (right)."""
    plt = _import_pyplot()
    means = layered_returns.mean() * 100.0
    cols = list(layered_returns.columns)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 6.4), dpi=150)
    colors = ["#c0392b" if v < 0 else "#2980b9" for v in means.values]
    x = np.arange(len(cols))
    bars = ax1.bar(x, means.values, color=colors, alpha=0.85, width=0.58)
    ax1.axhline(0.0, color="#333333", linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Q{int(c) + 1}" for c in cols])
    ax1.set_ylabel("单期平均前向收益 (%)")
    ax1.set_title("各分层平均收益")
    ax1.grid(True, axis="y", alpha=0.25)
    for b in bars:
        h = b.get_height()
        ax1.annotate(
            f"{h:+.2f}%",
            xy=(b.get_x() + b.get_width() / 2, h),
            xytext=(0, 4 if h >= 0 else -12),
            textcoords="offset points",
            ha="center",
            fontsize=9.5,
        )

    if len(cols) >= 2:
        ls = (layered_returns[cols[-1]] - layered_returns[cols[0]]).fillna(0.0)
        ls_cum = (1.0 + ls).cumprod()
        ax2.plot(ls_cum.index, ls_cum.values, color="#16a085", linewidth=2.2, label="多空累计净值 (Top - Bottom)")
        ax2.axhline(1.0, color="#7f8c8d", linestyle="--", linewidth=1.0)
        ax2.set_ylabel("累计净值（起点 = 1.0）")
        ax2.set_title("多空组合净值轨迹")
        ax2.grid(True, alpha=0.25)
        ax2.legend(loc="upper left", fontsize=10)

    fig.suptitle(title, fontsize=14.5, y=0.98)
    return _finalize(fig, save_path, watermark)


def plot_deflated_sharpe(
    trials_df: pd.DataFrame,
    *,
    title: str = "调参次数与夏普水分：表观最高夏普 vs Deflated Sharpe 有效概率",
    save_path: str | Path | None = None,
    watermark: str | None = DEFAULT_WATERMARK,
) -> "Figure":
    """Plot observed max Sharpe vs Deflated Sharpe Ratio probability across trial counts."""
    plt = _import_pyplot()
    fig, ax1 = plt.subplots(figsize=(12.8, 7.2), dpi=150)
    ax2 = ax1.twinx()

    x = list(range(len(trials_df)))
    ax1.bar(
        x,
        trials_df["best_observed_sharpe"],
        width=0.5,
        color="#e67e22",
        alpha=0.82,
        label="调参后最高表观夏普",
    )
    ax2.plot(
        x,
        trials_df["deflated_sharpe_prob"],
        color="#2980b9",
        marker="o",
        linewidth=2.4,
        label="Deflated Sharpe 真实有效概率 P(SR*>0)",
    )
    ax2.axhline(0.95, color="#27ae60", linestyle="--", linewidth=1.2, label="95% 置信门槛")

    ax1.set_xticks(x)
    ax1.set_xticklabels([str(v) for v in trials_df["n_trials"]])
    ax1.set_xlabel("尝试参数/策略次数 N（纯随机噪声，真实 Alpha = 0）", fontsize=12)
    ax1.set_ylabel("观测到的最高夏普比率", fontsize=12, color="#d35400")
    ax2.set_ylabel("Deflated Sharpe 概率", fontsize=12, color="#2980b9")
    top_sr = float(trials_df["best_observed_sharpe"].max()) if len(trials_df) > 0 else 2.0
    ax1.set_ylim(0, max(2.75, top_sr * 1.28))
    ax2.set_ylim(0, 1.25)
    ax1.set_title(title, fontsize=15, pad=14)
    ax1.grid(True, axis="y", alpha=0.25)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=10.5)
    return _finalize(fig, save_path, watermark)
