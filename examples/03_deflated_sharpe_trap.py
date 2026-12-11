"""Example 03: Multiple-testing trap — Observed Sharpe vs Deflated Sharpe Ratio.

Demonstrates how searching 1..500 random strategies produces a high naive Sharpe
purely by luck, and how Deflated Sharpe Ratio exposes the overfitting.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ashare_bt import deflated_sharpe, sharpe_ratio


def main(save_chart: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(2026)
    n_days = 504  # ~2 years of pure zero-alpha noise
    trial_counts = [1, 5, 10, 25, 50, 100, 250, 500]
    rows = []

    # Generate 500 pure noise strategies (true expected excess return = 0)
    noise_matrix = rng.normal(0.0, 0.012, size=(500, n_days))
    for k in trial_counts:
        sub = noise_matrix[:k]
        srs = [sharpe_ratio(pd.Series(r), rf=0.0) for r in sub]
        best_idx = int(np.argmax(srs))
        best_sr = float(srs[best_idx])
        dsr = deflated_sharpe(best_sr, n_trials=k, returns=pd.Series(sub[best_idx]))
        rows.append({"n_trials": k, "best_observed_sharpe": best_sr, "deflated_sharpe_prob": dsr})

    df = pd.DataFrame(rows)
    print("=== Pure Noise Multiple-Testing Trap (True Alpha = 0) ===")
    print(df.to_string(index=False))

    if save_chart:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False

        out_dir = Path(__file__).resolve().parent.parent / "output"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "deflated_sharpe_trap.png"

        fig, ax1 = plt.subplots(figsize=(12.8, 7.2), dpi=150)
        ax2 = ax1.twinx()

        x = range(len(df))
        ax1.bar(x, df["best_observed_sharpe"], width=0.5, color="#e67e22", alpha=0.8, label="调参后最高表观夏普")
        ax2.plot(
            x,
            df["deflated_sharpe_prob"],
            color="#2980b9",
            marker="o",
            linewidth=2.4,
            label="Deflated Sharpe 真实有效概率 P(SR*>0)",
        )
        ax2.axhline(0.95, color="#27ae60", linestyle="--", linewidth=1.2, label="95% 置信门槛")

        ax1.set_xticks(list(x))
        ax1.set_xticklabels([str(v) for v in df["n_trials"]])
        ax1.set_xlabel("尝试参数/策略次数 N（纯随机噪声，真实 Alpha = 0）", fontsize=12)
        ax1.set_ylabel("观测到的最高夏普比率", fontsize=12, color="#d35400")
        ax2.set_ylabel("Deflated Sharpe 概率", fontsize=12, color="#2980b9")
        ax1.set_ylim(0, 2.75)
        ax2.set_ylim(0, 1.25)
        ax1.set_title("调参 100 次后，你的高夏普策略还剩多少含金量？", fontsize=15, pad=14)
        ax1.grid(True, axis="y", alpha=0.25)

        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=10.5)
        fig.text(
            0.99,
            0.01,
            "ashare-bt 演示脚本 · Bailey & López de Prado (2014) Deflated Sharpe Ratio",
            ha="right",
            fontsize=9,
            color="#666666",
        )
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)
        print(f"Saved chart: {out_path}")

    return df


if __name__ == "__main__":
    main()
