# TiaBTC Funding Reflexivity Strategy

一个学习 TiaBTC 形态/资金费率思路后整理出的 BTCUSDT 永续资金费率策略研究包。

核心思想：不预测 BTC 方向，只在资金费率足够拥挤时站到收钱的一侧，并用低换手规则控制 Binance VIP0 手续费磨损。

## 目录

- `scripts/tiabtc_funding_carry_backtest.py`：回测脚本和 HTML 报告生成器
- `reports/tiabtc_funding_carry_report.html`：中文回测审计报告
- `data/btcusdt_funding.csv`：BTCUSDT 永续资金费率数据
- `data/tiabtc_funding_carry_returns.csv`：逐资金费率事件收益明细
- `data/screenshots/`：视频学习笔记截图
- `notes/tiabtc-pattern-thinking.md`：TiaBTC 形态分析学习笔记

## 策略规则

- 资金费率周期是 8 小时，不是日线，也不是 4H K 线。
- 上一期资金费率高于 `+0.03%`：下一期持有 `多现货 / 空永续`。
- 上一期资金费率低于 `-0.03%`：下一期持有 `空现货对冲 / 多永续`。
- 上一期资金费率在阈值带内：维持现有方向，减少零轴附近反复换边。
- 名义杠杆：`5x`。
- 手续费按 Binance VIP0 风格逐笔扣：
  - 现货：`0.10%`
  - U 本位永续 taker：`0.05%`
  - 不使用 BNB 折扣

## 无未来函数说明

回测使用 `previous_funding_rate = funding_rate.shift(1)`。

也就是说，`T` 时刻的仓位由 `T-8h` 的资金费率决定；`T` 时刻刚结算出来的资金费率只用于计算 `T` 这一笔收益，然后才可能影响 `T+8h` 的仓位。

脚本和 HTML 报告里都包含可复现的无未来函数审计表。

## 运行

```bash
pip install -r requirements.txt
python scripts/tiabtc_funding_carry_backtest.py
```

运行后会更新：

- `reports/tiabtc_funding_carry_report.html`
- `data/tiabtc_funding_carry_returns.csv`

## 当前回测摘要

含 Binance VIP0 手续费后的当前报告结果：

| 区间 | CAGR | Sharpe | 最大回撤 |
|---|---:|---:|---:|
| 2020-2022 | 110.19% | 14.00 | -13.45% |
| 2021-2024 | 76.53% | 13.74 | -15.82% |
| 2024-2026 | 42.78% | 22.64 | -2.04% |
| 2020-2026 overall | 71.12% | 13.91 | -15.82% |

这是一份研究回测，不构成投资建议。报告未建模借币可得性、基差漂移、爆仓、保证金折扣、交易所宕机、税费、滑点、买卖价差和执行失败等风险。
