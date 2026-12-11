"""Unit tests for ParquetDataStore, synthetic data, and non-ASCII path safety."""

from __future__ import annotations

from pathlib import Path

from ashare_bt import ParquetDataStore, generate_sample_market


def test_parquet_store_roundtrip_and_non_ascii_path(tmp_path: Path):
    bars, bench = generate_sample_market(n_stocks=10, n_days=30, seed=5)
    assert len(bench) == 30
    assert {"date", "code", "open", "close", "is_st"}.issubset(bars.columns)

    cn_dir = tmp_path / "量化回测缓存_测试"
    store = ParquetDataStore(cn_dir)
    saved = store.save("sample_bars", bars)
    assert saved.exists()

    loaded = store.load("sample_bars")
    assert len(loaded) == len(bars)
    assert set(loaded["code"].unique()) == set(bars["code"].unique())
