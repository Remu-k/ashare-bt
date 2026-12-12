# 因子检验、合成与防过拟合

## 1. 截面预处理管道

`preprocess_factor(factor, size=..., industry=...)` 按交易日执行：

1. **MAD 去极值**：截断至 `[median - n*MAD, median + n*MAD]`；
2. **Z-Score 标准化**；
3. **OLS 市值与行业中性化**（可选）：对 `log(total_mv)` 与行业哑变量回归取残差，再标准化。

## 2. 三重统计检验 (`FactorTester`)

- **RankIC + Newey-West HAC**：由于多日持仓期前向收益存在重叠自相关，传统 `t-stat` 会系统性虚高；`ic_report()` 默认输出 Newey-West HAC 调整后的 `ICIR_HAC`、`t_stat_HAC` 及多滞后阶敏感度 `hac_sensitivity`。
- **五分组单调性**：`layered_returns(n_groups=5)` 与 `plot_quintile_returns()`。
- **Fama-MacBeth 回归**：逐期截面斜率序列的 Newey-West HAC 检验。

## 3. 防前视多因子合成 (`ashare_bt.portfolio`)

`ic_weight()` 和 `max_icir_weight()` 强制使用 `shift(horizon + 1)`：第 `t` 日的前向收益跨越 `[t, t + horizon]`，直到 `t + horizon` 收盘才实现，因此第 `t` 期因子权重绝不使用 `t - horizon` 之后的 IC。

## 4. 多重试错校正 (`deflated_sharpe`)

实现 Bailey & López de Prado (2014) **Deflated Sharpe Ratio**，在输入年化夏普时自动还原至日频尺度计算抽样方差，避免将 500 次随机试错得到的最高夏普误认为真实 Alpha。
