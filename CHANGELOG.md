# Changelog

All notable changes to `ashare-bt` are documented in this file.

## [0.2.0] - 2026-12-12

### Added
- **Multi-factor & Portfolio Module** (`ashare_bt.portfolio`):
  - `equal_weight`, `ic_weight`, `max_icir_weight` with strict `horizon + 1` trading-day lag to eliminate forward-return look-ahead;
  - `combine_factors` with per-stock valid-factor `|w|` re-normalization (coverage neutrality);
  - `build_top_n_weights` supporting `D`/`W`/`M`/`Q` rebalancing, CH-3 small-cap filtering, point-in-time ST filtering, and iterative single-stock weight capping;
  - `align_pit_financial` supporting both look-ahead-free `"pit"` (`ann_date`) and benchmark `"report_date"` (`end_date`) modes.
- **Publication-Grade Plotting Module** (`ashare_bt.plotting`):
  - `plot_nav_drawdown`, `plot_ab_comparison`, `plot_quintile_returns`, `plot_deflated_sharpe`, plus `BacktestResult.plot()`;
  - Cross-platform CJK font fallback and unified compliance watermark.
- **CLI Utilities** (`ashare-bt` entrypoint):
  - `ashare-bt selftest` (Python, OpenSSL/HTTPS, non-ASCII path I/O, core/optional deps, engine smoke test);
  - `ashare-bt config-tushare` (masked Tushare token `.env` configuration wizard);
  - `ashare-bt demo` (5-second offline naive vs realistic A/B demo).
- **Interactive Jupyter Notebooks** (`notebooks/01`–`03`) covering quickstart multi-factor pipeline, A/B constraint decomposition, survivorship bias, PIT financial alignment, and Deflated Sharpe Ratio.
- **Bilingual Documentation**: English `README_EN.md`, embedded comparison charts in `docs/assets/`, and `mkdocs.yml` documentation site (`docs/`).

### Fixed
- Fixed iterative weight capping in `_cap_weights` so already-capped positions never receive redistributed excess weight on subsequent iterations.

## [0.1.0] - 2026-12-12

### Added
- Initial standalone release with look-ahead-free event-driven `BacktestEngine`, date-aware China A-share rules (`rules.py`, `constraints.py`), MAD/Z-Score/OLS neutralization & `FactorTester` (Newey-West HAC, quintiles, Fama-MacBeth), `deflated_sharpe`, `ParquetDataStore`, AKShare/Tushare adapters, synthetic market generator, 3 example scripts, and cross-platform CI.
