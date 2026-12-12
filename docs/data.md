# 数据源与财报 PIT 对齐

> **合规原则**：`ashare-bt` 不内置、不分发、不转售任何真实证券行情或财务数据。

## 1. 本地缓存 (`ParquetDataStore`)

自动优先使用 Parquet 存储（需 `pyarrow`），若未安装则透明降级为 CSV，兼容中文路径。

## 2. 外部行情适配

- **AKShare（免费免 Token）**：`load_akshare_daily(codes, start_date, end_date, adjust="hfq", cache_dir=...)`
- **Tushare Pro（自带 Token）**：先运行 `ashare-bt config-tushare` 将您本人的 `TUSHARE_TOKEN` 安全写入 `.env`，再调用 `load_tushare_daily(...)`。

## 3. 财报 Point-in-Time (PIT) 对齐

```python
from ashare_bt import align_pit_financial

# 正确口径：严格按公告日 ann_date 对齐，杜绝财报前视偏差
pit = align_pit_financial(bars, financials, value_cols=("roe",), mode="pit")

# 对照口径：按报告期期末 end_date 对齐（仅用于演示前视偏差的水分大小）
naive = align_pit_financial(bars, financials, value_cols=("roe",), mode="report_date")
```
