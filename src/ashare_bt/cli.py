"""Command-line utilities for ashare-bt (selftest, Tushare wizard, 5-second demo).

Security note: ``config-tushare`` reads tokens via masked input and NEVER echoes
plaintext credentials to stdout or logs.
"""

from __future__ import annotations

import argparse
import getpass
import importlib
import os
import platform
import sys
import tempfile
from pathlib import Path

import pandas as pd

from ashare_bt.config import BacktestConfig
from ashare_bt.data import ParquetDataStore, generate_sample_market
from ashare_bt.engine import BacktestEngine
from ashare_bt.portfolio import build_top_n_weights


def cmd_selftest() -> int:
    """Verify Python runtime, OpenSSL/HTTPS, non-ASCII path I/O, and core engine."""
    ok = True
    print(f"ashare-bt selftest | Python {platform.python_version()} | {platform.platform()}")
    print(f"Executable: {sys.executable}")
    print(f"Working dir: {Path.cwd()}")

    # 1. OpenSSL / HTTPS check (common Windows non-ASCII venv pitfall)
    try:
        import ssl

        print(f"[OK] OpenSSL: {ssl.OPENSSL_VERSION}")
    except Exception as exc:  # noqa: BLE001
        ok = False
        print(f"[FAIL] ssl import failed: {exc}")
        print(
            "       Hint: On Windows, avoid creating virtualenvs inside paths with non-ASCII "
            "characters (e.g. move venv to C:\\venvs\\ashare-bt)."
        )

    # 2. Core & optional packages
    for mod, required in [
        ("numpy", True),
        ("pandas", True),
        ("scipy", True),
        ("statsmodels", True),
        ("matplotlib", False),
        ("pyarrow", False),
        ("akshare", False),
        ("tushare", False),
    ]:
        try:
            m = importlib.import_module(mod)
            ver = getattr(m, "__version__", "installed")
            print(f"[OK] {mod}: {ver}")
        except ImportError:
            tag = "FAIL" if required else "OPTIONAL"
            if required:
                ok = False
            print(f"[{tag}] {mod}: not installed")

    # 3. Non-ASCII path Parquet/CSV round-trip + mini backtest
    try:
        bars, bench = generate_sample_market(n_stocks=12, n_days=60, seed=7)
        with tempfile.TemporaryDirectory(prefix="量化回测_自检_") as td:
            store = ParquetDataStore(Path(td) / "缓存")
            saved = store.save("selftest", bars)
            loaded = store.load("selftest")
            assert len(loaded) == len(bars), "round-trip row count mismatch"
        df = bars.sort_values(["code", "date"]).copy()
        df["score"] = -df.groupby("code")["close"].pct_change(5)
        tw = build_top_n_weights(df[["date", "code", "score"]].dropna(), top_n=4, freq="M")
        res = BacktestEngine(tw, bars, BacktestConfig.realistic()).run()
        rep = res.summary(bench)
        print(
            f"[OK] Non-ASCII I/O ({saved.suffix}) & Engine smoke test: "
            f"{rep['trade_count']} trades, {rep['rejection_count']} rejections"
        )
    except Exception as exc:  # noqa: BLE001
        ok = False
        print(f"[FAIL] Engine/IO smoke test failed: {exc}")

    # 4. Tushare token presence (never print value)
    has_ts = bool(os.environ.get("TUSHARE_TOKEN", "").strip())
    print(f"[INFO] TUSHARE_TOKEN env var: {'set (redacted)' if has_ts else 'not set'}")
    return 0 if ok else 1


def _upsert_env_key(env_path: Path, key: str, value: str) -> None:
    lines: list[str] = []
    replaced = False
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith(f"{key}="):
                lines.append(f"{key}={value}")
                replaced = True
            else:
                lines.append(line)
    if not replaced:
        lines.append(f"{key}={value}")
    env_path.parent.mkdir(parents=True, exist_ok=True)
    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def cmd_config_tushare(env_file: str, check_only: bool) -> int:
    """Safely configure or verify TUSHARE_TOKEN in a local .env file."""
    env_path = Path(env_file)
    if check_only:
        in_env = bool(os.environ.get("TUSHARE_TOKEN", "").strip())
        in_file = False
        if env_path.exists():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith("TUSHARE_TOKEN=") and line.split("=", 1)[1].strip():
                    in_file = True
        print(f"Environment TUSHARE_TOKEN : {'set' if in_env else 'not set'}")
        print(f"File ({env_path}) TUSHARE_TOKEN: {'set' if in_file else 'not set'}")
        return 0 if (in_env or in_file) else 1

    print("Configure your own Tushare Pro token (input is hidden and never logged).")
    token = getpass.getpass("Enter TUSHARE_TOKEN: ").strip()
    if not token:
        print("Aborted: empty token.")
        return 1
    _upsert_env_key(env_path, "TUSHARE_TOKEN", token)
    print(f"[OK] Saved TUSHARE_TOKEN to {env_path.resolve()} (make sure .env is in .gitignore).")
    return 0


def cmd_demo(output_dir: str, no_plot: bool) -> int:
    """Run a 5-second offline A/B backtest demo (naive vs realistic A-share rules)."""
    bars, bench = generate_sample_market(n_stocks=40, n_days=400, seed=42)
    df = bars.sort_values(["code", "date"]).copy()
    df["score"] = -df.groupby("code")["close"].pct_change(5)
    tw = build_top_n_weights(
        df[["date", "code", "score"]].dropna(),
        top_n=8,
        freq="W",
        weighting="equal",
        max_weight=0.20,
    )
    res_naive = BacktestEngine(tw, bars, BacktestConfig.naive()).run()
    res_real = BacktestEngine(tw, bars, BacktestConfig.realistic()).run()
    sn = res_naive.summary(bench)
    sr = res_real.summary(bench)

    print("=== ashare-bt Offline Demo (Synthetic Data — Educational Only) ===")
    print(f"Naive     : AnnRet={sn['annual_return']:+.2%} | Sharpe={sn['sharpe_ratio']:+.2f} | MDD={sn['max_drawdown']:.2%}")
    print(f"Realistic : AnnRet={sr['annual_return']:+.2%} | Sharpe={sr['sharpe_ratio']:+.2f} | MDD={sr['max_drawdown']:.2%}")
    print(f"Phantom Alpha Gap : {(sn['annual_return'] - sr['annual_return']):+.2%}/yr")
    print(f"Rejections        : {sr['rejection_breakdown']}")

    if not no_plot:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from ashare_bt.plotting import plot_ab_comparison

            out_path = Path(output_dir) / "ashare_bt_demo_ab.png"
            fig = plot_ab_comparison(res_naive, res_real, bench, save_path=out_path)
            plt.close(fig)
            print(f"[OK] Saved chart: {out_path.resolve()}")
        except ImportError:
            print("[INFO] matplotlib not installed; skipped chart export (pip install 'ashare-bt[viz]').")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ashare-bt",
        description="Honest, look-ahead-free A-share backtest engine CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("selftest", help="Check Python/SSL/non-ASCII path and run engine smoke test.")

    p_ts = sub.add_parser("config-tushare", help="Safely save your own TUSHARE_TOKEN into .env.")
    p_ts.add_argument("--env-file", default=".env", help="Path to .env file (default: .env)")
    p_ts.add_argument("--check", action="store_true", help="Only check whether token is configured.")

    p_demo = sub.add_parser("demo", help="Run 5-second offline A/B comparison demo.")
    p_demo.add_argument("--output-dir", default="output", help="Directory for output chart.")
    p_demo.add_argument("--no-plot", action="store_true", help="Print metrics without saving PNG.")

    args = parser.parse_args(argv)
    if args.command == "selftest":
        return cmd_selftest()
    if args.command == "config-tushare":
        return cmd_config_tushare(args.env_file, args.check)
    if args.command == "demo":
        return cmd_demo(args.output_dir, args.no_plot)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
