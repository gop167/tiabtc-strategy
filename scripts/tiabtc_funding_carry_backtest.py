#!/usr/bin/env python3
"""
TiaBTC-inspired funding reflexivity carry strategy.

No-lookahead rule:
- At funding event t, the strategy can know funding(t), but cannot trade in time
  to receive it.
- It changes the next interval's delta-neutral carry direction only when
  funding(t) is crowded enough to clear the threshold.
- PnL at t+1 uses funding(t+1) and the direction selected at t.

Position convention:
- previous funding > 0: long spot / short perpetual, receive positive funding.
- previous funding < 0: short spot or margin hedge / long perpetual, receive negative funding.
- previous funding == 0: flat.

This is a research backtest, not investment advice. It models funding income and
Binance VIP0 trading fees, but does not model borrow availability, basis drift,
liquidation, collateral haircuts, tax, exchange downtime, slippage, spread, or
operational failure.
"""

from __future__ import annotations

import html
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
REPORT_DIR = ROOT / "reports"

FUNDING_CSV = DATA_DIR / "btcusdt_funding.csv"
OUT_RETURNS_CSV = DATA_DIR / "tiabtc_funding_carry_returns.csv"
OUT_REPORT = REPORT_DIR / "tiabtc_funding_carry_report.html"


CONFIG = {
    "symbol": "BTCUSDT perpetual funding",
    "initial_equity": 10_000.0,
    "notional_leverage": 5.0,
    "spot_vip0_fee": 0.0010,
    "futures_vip0_taker_fee": 0.0005,
    "bnb_fee_discount": False,
    "funding_entry_threshold": 0.0003,
    "start": "2020-01-01",
    "end": "2026-06-08",
}


PERIODS = [
    ("2020-2022", "2020-01-01", "2023-01-01"),
    ("2021-2024", "2021-01-01", "2025-01-01"),
    ("2024-2026", "2024-01-01", "2026-06-08"),
    ("2020-2026 overall", "2020-01-01", "2026-06-08"),
]


@dataclass
class Metrics:
    period: str
    start: str
    end: str
    observations: int
    initial_equity: float
    final_equity: float
    total_return: float
    cagr: float
    sharpe: float
    max_drawdown: float
    win_rate: float
    profit_factor: float
    avg_return: float
    worst_event: float
    total_trading_fee: float
    turnover_multiple: float
    switches: int


def pct(x: float) -> str:
    return f"{x * 100:,.2f}%"


def money(x: float) -> str:
    return f"${x:,.2f}"


def num(x: float) -> str:
    if math.isinf(x):
        return "∞"
    return f"{x:,.2f}"


def goal_tag(ok: bool) -> tuple[str, str]:
    return ("PASS", "pass") if ok else ("FAIL", "fail")


def load_funding() -> pd.DataFrame:
    if not FUNDING_CSV.exists():
        raise FileNotFoundError(f"Missing {FUNDING_CSV}")
    df = pd.read_csv(FUNDING_CSV)
    df["funding_time"] = pd.to_datetime(df["funding_time"], utc=True, format="mixed")
    df["funding_rate"] = df["funding_rate"].astype(float)
    df = df.dropna(subset=["funding_time", "funding_rate"]).sort_values("funding_time")
    start = pd.Timestamp(CONFIG["start"], tz="UTC")
    end = pd.Timestamp(CONFIG["end"], tz="UTC")
    return df[(df["funding_time"] >= start) & (df["funding_time"] < end)].reset_index(drop=True)


def signal_from_previous_funding(previous_rate: pd.Series) -> pd.Series:
    threshold = CONFIG["funding_entry_threshold"]
    side = 0.0
    sides: list[float] = []
    for rate in previous_rate:
        if pd.isna(rate):
            sides.append(np.nan)
            continue
        if rate > threshold:
            side = 1.0
        elif rate < -threshold:
            side = -1.0
        sides.append(side)
    return pd.Series(sides, index=previous_rate.index, dtype=float)


def build_returns(funding: pd.DataFrame) -> pd.DataFrame:
    out = funding.copy()
    out["previous_funding_rate"] = out["funding_rate"].shift(1)
    out["carry_side"] = signal_from_previous_funding(out["previous_funding_rate"]).fillna(0.0)
    out["previous_side"] = out["carry_side"].shift(1).fillna(0.0)
    out["side_turnover"] = (out["carry_side"] - out["previous_side"]).abs()
    out["switched"] = (out["side_turnover"] > 0).astype(int)
    out.loc[out["previous_funding_rate"].isna(), "switched"] = 0
    out.loc[out["previous_funding_rate"].isna(), "side_turnover"] = 0.0
    out["spot_turnover"] = CONFIG["notional_leverage"] * out["side_turnover"]
    out["futures_turnover"] = CONFIG["notional_leverage"] * out["side_turnover"]
    out["gross_return"] = CONFIG["notional_leverage"] * out["carry_side"] * out["funding_rate"]
    out["trading_fee"] = (
        out["spot_turnover"] * CONFIG["spot_vip0_fee"]
        + out["futures_turnover"] * CONFIG["futures_vip0_taker_fee"]
    )
    out["net_return"] = out["gross_return"] - out["trading_fee"]
    out = out.dropna(subset=["previous_funding_rate"]).reset_index(drop=True)
    out["equity"] = CONFIG["initial_equity"] * (1 + out["net_return"]).cumprod()
    out["cummax_equity"] = out["equity"].cummax()
    out["drawdown"] = out["equity"] / out["cummax_equity"] - 1
    out["position_label"] = np.where(
        out["carry_side"] > 0,
        "long spot / short perp",
        np.where(out["carry_side"] < 0, "short spot hedge / long perp", "flat"),
    )
    return out


def metrics_for_period(funding: pd.DataFrame, label: str, start: str, end: str) -> Metrics:
    start_ts = pd.Timestamp(start, tz="UTC")
    end_ts = pd.Timestamp(end, tz="UTC")
    sub_funding = funding[(funding["funding_time"] >= start_ts) & (funding["funding_time"] < end_ts)].copy()
    sub = build_returns(sub_funding)
    if sub.empty:
        raise ValueError(f"No rows for period {label}")
    equity = CONFIG["initial_equity"] * (1 + sub["net_return"]).cumprod()
    total_return = equity.iloc[-1] / CONFIG["initial_equity"] - 1
    days = max((sub["funding_time"].iloc[-1] - sub["funding_time"].iloc[0]).total_seconds() / 86400, 1)
    cagr = (equity.iloc[-1] / CONFIG["initial_equity"]) ** (365.25 / days) - 1
    std = sub["net_return"].std(ddof=0)
    sharpe = 0.0 if std == 0 else sub["net_return"].mean() / std * math.sqrt(3 * 365.25)
    drawdown = equity / equity.cummax() - 1
    wins = sub[sub["net_return"] > 0]["net_return"]
    losses = sub[sub["net_return"] < 0]["net_return"]
    profit_factor = float("inf") if losses.empty else wins.sum() / abs(losses.sum())
    return Metrics(
        period=label,
        start=start,
        end=end,
        observations=len(sub),
        initial_equity=CONFIG["initial_equity"],
        final_equity=float(equity.iloc[-1]),
        total_return=float(total_return),
        cagr=float(cagr),
        sharpe=float(sharpe),
        max_drawdown=float(drawdown.min()),
        win_rate=float((sub["net_return"] > 0).mean()),
        profit_factor=float(profit_factor),
        avg_return=float(sub["net_return"].mean()),
        worst_event=float(sub["net_return"].min()),
        total_trading_fee=float(sub["trading_fee"].sum()),
        turnover_multiple=float(sub["spot_turnover"].sum() + sub["futures_turnover"].sum()),
        switches=int(sub["switched"].sum()),
    )


def metrics_table(metrics: Iterable[Metrics]) -> str:
    rows = []
    for m in metrics:
        rows.append(
            "<tr>"
            f"<td>{html.escape(m.period)}</td>"
            f"<td>{html.escape(m.start)} to {html.escape(m.end)}</td>"
            f"<td>{m.observations:,}</td>"
            f"<td>{money(m.final_equity)}</td>"
            f"<td>{pct(m.total_return)}</td>"
            f"<td>{pct(m.cagr)}</td>"
            f"<td>{num(m.sharpe)}</td>"
            f"<td>{pct(m.max_drawdown)}</td>"
            f"<td>{pct(m.win_rate)}</td>"
            f"<td>{num(m.profit_factor)}</td>"
            f"<td>{pct(m.total_trading_fee)}</td>"
            f"<td>{m.turnover_multiple:,.1f}x</td>"
            f"<td>{m.switches:,}</td>"
            "</tr>"
        )
    return (
        "<table><thead><tr>"
        "<th>Period</th><th>Window</th><th>Funding Events</th><th>Final Equity</th>"
        "<th>Total Return</th><th>CAGR</th><th>Sharpe</th><th>Max DD</th>"
        "<th>Win Rate</th><th>Profit Factor</th><th>Fee Drag</th><th>Total Turnover</th><th>Switches</th>"
        "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def line_svg(values: list[float], labels: list[str], width: int = 980, height: int = 300, stroke: str = "#2563eb") -> str:
    if not values:
        return ""
    pad_l, pad_r, pad_t, pad_b = 72, 20, 18, 38
    inner_w = width - pad_l - pad_r
    inner_h = height - pad_t - pad_b
    vmin, vmax = min(values), max(values)
    if math.isclose(vmin, vmax):
        vmin -= 1
        vmax += 1

    def point(i: int, value: float) -> tuple[float, float]:
        x = pad_l + inner_w * i / max(len(values) - 1, 1)
        y = pad_t + inner_h * (1 - (value - vmin) / (vmax - vmin))
        return x, y

    ticks = []
    for frac in [0, 0.25, 0.5, 0.75, 1]:
        value = vmin + (vmax - vmin) * frac
        _, y = point(0, value)
        ticks.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width-pad_r}" y2="{y:.1f}" stroke="#e5e7eb"/>'
            f'<text x="8" y="{y+4:.1f}" fill="#6b7280" font-size="11">{html.escape(f"{value:,.0f}")}</text>'
        )
    xlabels = []
    for frac in [0, 0.25, 0.5, 0.75, 1]:
        idx = int((len(values) - 1) * frac)
        x, _ = point(idx, values[idx])
        xlabels.append(f'<text x="{x:.1f}" y="{height-10}" text-anchor="middle" fill="#6b7280" font-size="11">{html.escape(labels[idx])}</text>')
    points = " ".join(f"{point(i, v)[0]:.1f},{point(i, v)[1]:.1f}" for i, v in enumerate(values))
    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" role="img">'
        f'<rect width="{width}" height="{height}" fill="white"/>'
        + "".join(ticks)
        + f'<polyline points="{points}" fill="none" stroke="{stroke}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>'
        + "".join(xlabels)
        + "</svg>"
    )


def sampled_chart(returns: pd.DataFrame, column: str, scale: float = 1.0, stroke: str = "#2563eb") -> str:
    step = max(1, math.ceil(len(returns) / 900))
    sample = returns.iloc[::step].copy()
    labels = [pd.Timestamp(x).strftime("%Y-%m") for x in sample["funding_time"]]
    values = (sample[column].astype(float) * scale).tolist()
    return line_svg(values, labels, stroke=stroke)


def table(headers: list[str], rows: list[list[str]]) -> str:
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def side_label(side: float) -> str:
    if side > 0:
        return "多现货 / 空合约"
    if side < 0:
        return "空现货对冲 / 多合约"
    return "空仓"


def max_streak(mask: pd.Series) -> int:
    best = current = 0
    for item in mask.astype(bool):
        if item:
            current += 1
            best = max(best, current)
        else:
            current = 0
    return best


def hours_text(hours: float) -> str:
    if hours >= 24:
        return f"{hours / 24:,.2f} 天"
    return f"{hours:,.2f} 小时"


def histogram_svg(
    values: pd.Series,
    bins: int = 40,
    width: int = 980,
    height: int = 280,
    fill: str = "#2563eb",
    scale: float = 100.0,
) -> str:
    vals = values.dropna().astype(float).to_numpy() * scale
    if len(vals) == 0:
        return "<p class=\"muted\">没有可画的数据。</p>"
    counts, edges = np.histogram(vals, bins=min(bins, max(1, len(vals))))
    max_count = max(int(counts.max()), 1)
    pad_l, pad_r, pad_t, pad_b = 58, 18, 18, 44
    inner_w = width - pad_l - pad_r
    inner_h = height - pad_t - pad_b
    bar_w = inner_w / len(counts)
    bars = []
    for i, count in enumerate(counts):
        h = inner_h * count / max_count
        x = pad_l + i * bar_w
        y = pad_t + inner_h - h
        color = "#dc2626" if edges[i + 1] < 0 else fill
        bars.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(bar_w - 1, 1):.1f}" height="{h:.1f}" fill="{color}" opacity="0.82"/>')
    labels = [
        (edges[0], pad_l, "start"),
        ((edges[0] + edges[-1]) / 2, pad_l + inner_w / 2, "middle"),
        (edges[-1], pad_l + inner_w, "end"),
    ]
    xlabels = "".join(
        f'<text x="{x:.1f}" y="{height-12}" text-anchor="{anchor}" fill="#6b7280" font-size="11">{value:.2f}%</text>'
        for value, x, anchor in labels
    )
    grid = (
        f'<line x1="{pad_l}" y1="{pad_t + inner_h}" x2="{width-pad_r}" y2="{pad_t + inner_h}" stroke="#e5e7eb"/>'
        f'<text x="8" y="{pad_t + 5}" fill="#6b7280" font-size="11">{max_count:,}</text>'
        f'<text x="8" y="{pad_t + inner_h + 4}" fill="#6b7280" font-size="11">0</text>'
    )
    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" role="img">'
        f'<rect width="{width}" height="{height}" fill="white"/>'
        + grid
        + "".join(bars)
        + xlabels
        + "</svg>"
    )


def bar_svg(
    labels: list[str],
    values: list[float],
    width: int = 980,
    height: int = 300,
    scale: float = 100.0,
) -> str:
    vals = [v * scale for v in values]
    if not vals:
        return "<p class=\"muted\">没有可画的数据。</p>"
    pad_l, pad_r, pad_t, pad_b = 62, 18, 18, 50
    inner_w = width - pad_l - pad_r
    inner_h = height - pad_t - pad_b
    vmin = min(min(vals), 0)
    vmax = max(max(vals), 0)
    if math.isclose(vmin, vmax):
        vmin -= 1
        vmax += 1

    def y(value: float) -> float:
        return pad_t + inner_h * (1 - (value - vmin) / (vmax - vmin))

    zero_y = y(0)
    bar_w = inner_w / len(vals)
    bars = []
    for i, value in enumerate(vals):
        x = pad_l + i * bar_w + bar_w * 0.12
        yy = y(max(value, 0))
        h = abs(y(value) - zero_y)
        color = "#2563eb" if value >= 0 else "#dc2626"
        bars.append(f'<rect x="{x:.1f}" y="{yy:.1f}" width="{bar_w*0.76:.1f}" height="{h:.1f}" fill="{color}" opacity="0.86"/>')
        bars.append(f'<text x="{x + bar_w*0.38:.1f}" y="{height-14}" text-anchor="middle" fill="#6b7280" font-size="11">{html.escape(labels[i])}</text>')
    ticks = (
        f'<line x1="{pad_l}" y1="{zero_y:.1f}" x2="{width-pad_r}" y2="{zero_y:.1f}" stroke="#9ca3af"/>'
        f'<text x="8" y="{y(vmax)+4:.1f}" fill="#6b7280" font-size="11">{vmax:.1f}%</text>'
        f'<text x="8" y="{y(vmin)+4:.1f}" fill="#6b7280" font-size="11">{vmin:.1f}%</text>'
    )
    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" role="img">'
        f'<rect width="{width}" height="{height}" fill="white"/>'
        + ticks
        + "".join(bars)
        + "</svg>"
    )


def risk_stats(returns: pd.DataFrame) -> dict[str, float | str | int]:
    r = returns["net_return"].astype(float)
    equity = returns["equity"].astype(float)
    days = max((returns["funding_time"].iloc[-1] - returns["funding_time"].iloc[0]).total_seconds() / 86400, 1)
    periods_per_year = 3 * 365.25
    cagr = (equity.iloc[-1] / CONFIG["initial_equity"]) ** (365.25 / days) - 1
    std = r.std(ddof=0)
    downside = r[r < 0]
    downside_std = downside.std(ddof=0)
    sharpe = 0.0 if std == 0 else r.mean() / std * math.sqrt(periods_per_year)
    sortino = 0.0 if downside_std == 0 or math.isnan(downside_std) else r.mean() / downside_std * math.sqrt(periods_per_year)
    drawdown = equity / equity.cummax() - 1
    max_dd = float(drawdown.min())
    dd_end = drawdown.idxmin()
    peak_before = equity.iloc[: dd_end + 1].idxmax()
    recovered = equity.iloc[dd_end:][equity.iloc[dd_end:] >= equity.iloc[peak_before]]
    recovery_idx = recovered.index[0] if not recovered.empty else None
    dd_days = (returns.loc[dd_end, "funding_time"] - returns.loc[peak_before, "funding_time"]).total_seconds() / 86400
    recovery_days = (
        (returns.loc[recovery_idx, "funding_time"] - returns.loc[dd_end, "funding_time"]).total_seconds() / 86400
        if recovery_idx is not None
        else math.nan
    )
    losses = r[r < 0]
    wins = r[r > 0]
    var_1 = float(r.quantile(0.01))
    var_5 = float(r.quantile(0.05))
    cvar_1 = float(r[r <= var_1].mean())
    cvar_5 = float(r[r <= var_5].mean())
    return {
        "observations": len(returns),
        "active_events": int((returns["carry_side"] != 0).sum()),
        "active_ratio": float((returns["carry_side"] != 0).mean()),
        "long_ratio": float((returns["carry_side"] > 0).mean()),
        "short_ratio": float((returns["carry_side"] < 0).mean()),
        "flat_ratio": float((returns["carry_side"] == 0).mean()),
        "final_equity": float(equity.iloc[-1]),
        "total_return": float(equity.iloc[-1] / CONFIG["initial_equity"] - 1),
        "cagr": float(cagr),
        "annual_vol": float(std * math.sqrt(periods_per_year)),
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "calmar": float(cagr / abs(max_dd)) if max_dd < 0 else float("inf"),
        "max_drawdown": max_dd,
        "max_dd_start": returns.loc[peak_before, "funding_time"].strftime("%Y-%m-%d %H:%M"),
        "max_dd_end": returns.loc[dd_end, "funding_time"].strftime("%Y-%m-%d %H:%M"),
        "max_dd_days": float(dd_days),
        "recovery_days": float(recovery_days),
        "event_mean": float(r.mean()),
        "event_median": float(r.median()),
        "event_std": float(std),
        "event_best": float(r.max()),
        "event_worst": float(r.min()),
        "win_rate": float((r > 0).mean()),
        "loss_rate": float((r < 0).mean()),
        "avg_win": float(wins.mean()) if not wins.empty else 0.0,
        "avg_loss": float(losses.mean()) if not losses.empty else 0.0,
        "payoff_ratio": float(wins.mean() / abs(losses.mean())) if not wins.empty and not losses.empty else float("inf"),
        "profit_factor": float(wins.sum() / abs(losses.sum())) if not losses.empty else float("inf"),
        "expectancy": float(r.mean()),
        "skew": float(r.skew()),
        "kurtosis": float(r.kurtosis()),
        "var_1": var_1,
        "var_5": var_5,
        "cvar_1": cvar_1,
        "cvar_5": cvar_5,
        "max_win_streak": max_streak(r > 0),
        "max_loss_streak": max_streak(r < 0),
        "gross_return_sum": float(returns["gross_return"].sum()),
        "fee_sum": float(returns["trading_fee"].sum()),
        "net_return_sum": float(returns["net_return"].sum()),
        "total_turnover": float(returns["spot_turnover"].sum() + returns["futures_turnover"].sum()),
        "switches": int(returns["switched"].sum()),
    }


def stats_table(stats: dict[str, float | str | int]) -> str:
    rows = [
        ["样本事件数", f"{int(stats['observations']):,}", "8 小时资金费率事件；第一条因 shift(1) 后剔除"],
        ["活跃事件占比", pct(float(stats["active_ratio"])), "非空仓事件数 / 总事件数"],
        ["多现货/空合约占比", pct(float(stats["long_ratio"])), "收正资金费率的一侧"],
        ["空现货/多合约占比", pct(float(stats["short_ratio"])), "收负资金费率的一侧"],
        ["空仓占比", pct(float(stats["flat_ratio"])), "阈值触发前为空仓"],
        ["总收益", pct(float(stats["total_return"])), "按权益曲线复利"],
        ["年化收益 CAGR", pct(float(stats["cagr"])), "按实际天数折算"],
        ["年化波动", pct(float(stats["annual_vol"])), "8 小时收益年化"],
        ["Sharpe", num(float(stats["sharpe"])), "无风险利率按 0 处理"],
        ["Sortino", num(float(stats["sortino"])), "只用下行波动"],
        ["Calmar", num(float(stats["calmar"])), "CAGR / 最大回撤绝对值"],
        ["最大回撤", pct(float(stats["max_drawdown"])), f"{stats['max_dd_start']} 到 {stats['max_dd_end']}"],
        ["最大回撤形成时间", f"{float(stats['max_dd_days']):,.1f} 天", "峰值到谷值"],
        ["回撤修复时间", "未修复" if math.isnan(float(stats["recovery_days"])) else f"{float(stats['recovery_days']):,.1f} 天", "谷值到重新创新高"],
        ["单事件平均收益", pct(float(stats["event_mean"])), "每 8 小时资金费率事件"],
        ["单事件中位数收益", pct(float(stats["event_median"])), "更抗极值"],
        ["单事件最好 / 最差", f"{pct(float(stats['event_best']))} / {pct(float(stats['event_worst']))}", "含 VIP0 手续费"],
        ["胜率 / 亏损率", f"{pct(float(stats['win_rate']))} / {pct(float(stats['loss_rate']))}", "按事件计"],
        ["平均盈利 / 平均亏损", f"{pct(float(stats['avg_win']))} / {pct(float(stats['avg_loss']))}", "按事件计"],
        ["盈亏比", num(float(stats["payoff_ratio"])), "平均盈利 / 平均亏损绝对值"],
        ["Profit Factor", num(float(stats["profit_factor"])), "盈利总和 / 亏损总和绝对值"],
        ["1% VaR / CVaR", f"{pct(float(stats['var_1']))} / {pct(float(stats['cvar_1']))}", "左尾风险"],
        ["5% VaR / CVaR", f"{pct(float(stats['var_5']))} / {pct(float(stats['cvar_5']))}", "左尾风险"],
        ["偏度 / 峰度", f"{num(float(stats['skew']))} / {num(float(stats['kurtosis']))}", "收益分布形态"],
        ["最长连续盈利 / 亏损", f"{int(stats['max_win_streak'])} / {int(stats['max_loss_streak'])}", "按 8 小时事件计"],
        ["资金费率毛收益合计", pct(float(stats["gross_return_sum"])), "算术合计，不是复利"],
        ["VIP0 手续费合计", pct(float(stats["fee_sum"])), "现货 0.10% + 合约 taker 0.05%"],
        ["净收益算术合计", pct(float(stats["net_return_sum"])), "毛收益 - 手续费"],
        ["总换手", f"{float(stats['total_turnover']):,.1f}x", "现货腿 + 合约腿"],
        ["换边次数", f"{int(stats['switches']):,}", "side 发生变化"],
    ]
    return table(["指标", "数值", "说明"], rows)


def build_holding_segments(returns: pd.DataFrame) -> pd.DataFrame:
    if returns.empty:
        return pd.DataFrame()
    segment_id = returns["carry_side"].ne(returns["carry_side"].shift()).cumsum()
    rows = []
    median_interval_hours = returns["funding_time"].diff().dt.total_seconds().dropna().median() / 3600
    if math.isnan(median_interval_hours):
        median_interval_hours = 8.0
    for _, group in returns.groupby(segment_id):
        first = group.iloc[0]
        last = group.iloc[-1]
        equity_before = first["equity"] / (1 + first["net_return"]) if not math.isclose(1 + first["net_return"], 0) else np.nan
        segment_return = (1 + group["net_return"]).prod() - 1
        rows.append(
            {
                "side": float(first["carry_side"]),
                "side_label": side_label(float(first["carry_side"])),
                "start": first["funding_time"],
                "end": last["funding_time"],
                "events": len(group),
                "hours": len(group) * median_interval_hours,
                "segment_return": float(segment_return),
                "gross_sum": float(group["gross_return"].sum()),
                "fee_sum": float(group["trading_fee"].sum()),
                "pnl": float(last["equity"] - equity_before),
                "start_equity": float(equity_before),
                "end_equity": float(last["equity"]),
                "best_event": float(group["net_return"].max()),
                "worst_event": float(group["net_return"].min()),
            }
        )
    return pd.DataFrame(rows)


def holding_summary_table(segments: pd.DataFrame) -> str:
    active = segments[segments["side"] != 0].copy()
    if active.empty:
        return "<p class=\"muted\">没有活跃持仓段。</p>"
    rows = [
        ["持仓段数量", f"{len(active):,}", "排除空仓段"],
        ["平均持仓", hours_text(float(active["hours"].mean())), "按 8 小时资金费率事件折算"],
        ["中位持仓", hours_text(float(active["hours"].median())), "按持仓段统计"],
        ["最长 / 最短持仓", f"{hours_text(float(active['hours'].max()))} / {hours_text(float(active['hours'].min()))}", "排除空仓段"],
        ["平均持仓段收益", pct(float(active["segment_return"].mean())), "每一段复利收益"],
        ["中位持仓段收益", pct(float(active["segment_return"].median())), "每一段复利收益"],
        ["最好 / 最差持仓段", f"{pct(float(active['segment_return'].max()))} / {pct(float(active['segment_return'].min()))}", "含 VIP0 手续费"],
        ["平均持仓段 PnL", money(float(active["pnl"].mean())), "按权益曲线美元值"],
        ["持仓段胜率", pct(float((active["segment_return"] > 0).mean())), "按持仓段计"],
    ]
    return table(["持仓指标", "数值", "说明"], rows)


def holding_segments_table(segments: pd.DataFrame, n: int = 12) -> str:
    active = segments[segments["side"] != 0].copy()
    if active.empty:
        return "<p class=\"muted\">没有活跃持仓段。</p>"
    rows = []
    for _, row in active.sort_values("start").tail(n).iterrows():
        rows.append(
            [
                row["start"].strftime("%Y-%m-%d %H:%M"),
                row["end"].strftime("%Y-%m-%d %H:%M"),
                html.escape(row["side_label"]),
                f"{int(row['events']):,}",
                hours_text(float(row["hours"])),
                pct(float(row["segment_return"])),
                pct(float(row["gross_sum"])),
                pct(float(row["fee_sum"])),
                money(float(row["pnl"])),
            ]
        )
    return table(["开始", "结束", "方向", "事件数", "持仓时长", "段收益", "毛收益", "手续费", "PnL"], rows)


def top_events_table(returns: pd.DataFrame, largest: bool, n: int = 10) -> str:
    sub = returns.sort_values("net_return", ascending=not largest).head(n)
    rows = []
    for _, row in sub.iterrows():
        rows.append(
            [
                row["funding_time"].strftime("%Y-%m-%d %H:%M"),
                html.escape(side_label(float(row["carry_side"]))),
                pct(float(row["previous_funding_rate"])),
                pct(float(row["funding_rate"])),
                pct(float(row["gross_return"])),
                pct(float(row["trading_fee"])),
                pct(float(row["net_return"])),
                money(float(row["equity"])),
            ]
        )
    return table(["时间 UTC", "方向", "上一期资金费率", "本期资金费率", "毛收益", "手续费", "净收益", "事件后权益"], rows)


def top_segments_table(segments: pd.DataFrame, largest: bool, n: int = 8) -> str:
    active = segments[segments["side"] != 0].copy()
    if active.empty:
        return "<p class=\"muted\">没有活跃持仓段。</p>"
    sub = active.sort_values("segment_return", ascending=not largest).head(n)
    rows = []
    for _, row in sub.iterrows():
        rows.append(
            [
                row["start"].strftime("%Y-%m-%d %H:%M"),
                row["end"].strftime("%Y-%m-%d %H:%M"),
                html.escape(row["side_label"]),
                f"{int(row['events']):,}",
                hours_text(float(row["hours"])),
                pct(float(row["segment_return"])),
                pct(float(row["fee_sum"])),
                money(float(row["pnl"])),
            ]
        )
    return table(["开始", "结束", "方向", "事件数", "持仓时长", "段收益", "手续费", "PnL"], rows)


def direction_table(returns: pd.DataFrame) -> str:
    rows = []
    for side in [1.0, -1.0, 0.0]:
        sub = returns[returns["carry_side"] == side]
        if sub.empty:
            continue
        wins = sub[sub["net_return"] > 0]["net_return"]
        losses = sub[sub["net_return"] < 0]["net_return"]
        pf = float("inf") if losses.empty else wins.sum() / abs(losses.sum())
        rows.append(
            [
                html.escape(side_label(side)),
                f"{len(sub):,}",
                pct(float(len(sub) / len(returns))),
                pct(float(sub["net_return"].mean())),
                pct(float(sub["net_return"].median())),
                pct(float((sub["net_return"] > 0).mean())),
                num(float(pf)),
                pct(float(sub["gross_return"].sum())),
                pct(float(sub["trading_fee"].sum())),
            ]
        )
    return table(["方向", "事件数", "占比", "平均净收益", "中位净收益", "胜率", "PF", "毛收益合计", "手续费合计"], rows)


def yearly_table(returns: pd.DataFrame) -> tuple[str, str]:
    rows = []
    labels = []
    values = []
    for year, sub in returns.groupby(returns["funding_time"].dt.year):
        equity = CONFIG["initial_equity"] * (1 + sub["net_return"]).cumprod()
        total_return = equity.iloc[-1] / CONFIG["initial_equity"] - 1
        std = sub["net_return"].std(ddof=0)
        sharpe = 0.0 if std == 0 else sub["net_return"].mean() / std * math.sqrt(3 * 365.25)
        dd = equity / equity.cummax() - 1
        rows.append(
            [
                str(year),
                f"{len(sub):,}",
                pct(float(total_return)),
                num(float(sharpe)),
                pct(float(dd.min())),
                pct(float((sub["net_return"] > 0).mean())),
                pct(float(sub["trading_fee"].sum())),
                f"{float(sub['spot_turnover'].sum() + sub['futures_turnover'].sum()):,.1f}x",
                f"{int(sub['switched'].sum()):,}",
            ]
        )
        labels.append(str(year))
        values.append(float(total_return))
    return table(["年份", "事件数", "年度收益", "Sharpe", "最大回撤", "胜率", "手续费", "总换手", "换边次数"], rows), bar_svg(labels, values)


def period_deep_table(funding: pd.DataFrame) -> str:
    rows = []
    for label, start, end in PERIODS:
        sub = funding[
            (funding["funding_time"] >= pd.Timestamp(start, tz="UTC"))
            & (funding["funding_time"] < pd.Timestamp(end, tz="UTC"))
        ].copy()
        curve = build_returns(sub)
        stats = risk_stats(curve)
        segments = build_holding_segments(curve)
        active_segments = segments[segments["side"] != 0]
        rows.append(
            [
                html.escape(label),
                pct(float(stats["cagr"])),
                num(float(stats["sharpe"])),
                num(float(stats["sortino"])),
                num(float(stats["calmar"])),
                pct(float(stats["max_drawdown"])),
                pct(float(stats["active_ratio"])),
                f"{len(active_segments):,}",
                hours_text(float(active_segments["hours"].mean())) if not active_segments.empty else "无",
                pct(float(stats["fee_sum"])),
                f"{float(stats['total_turnover']):,.1f}x",
                pct(float(stats["var_5"])),
                pct(float(stats["cvar_5"])),
            ]
        )
    return table(
        ["区间", "CAGR", "Sharpe", "Sortino", "Calmar", "最大回撤", "活跃占比", "持仓段", "平均持仓", "手续费", "总换手", "5% VaR", "5% CVaR"],
        rows,
    )


def no_lookahead_audit(funding: pd.DataFrame, returns: pd.DataFrame) -> dict[str, bool]:
    expected_previous = funding["funding_rate"].shift(1).dropna().reset_index(drop=True)
    previous_ok = np.allclose(
        returns["previous_funding_rate"].to_numpy(),
        expected_previous.to_numpy(),
        rtol=0,
        atol=0,
    )
    threshold = CONFIG["funding_entry_threshold"]
    side = 0.0
    reconstructed: list[float] = []
    for rate in expected_previous:
        if rate > threshold:
            side = 1.0
        elif rate < -threshold:
            side = -1.0
        reconstructed.append(side)
    side_ok = np.allclose(returns["carry_side"].to_numpy(), np.array(reconstructed), rtol=0, atol=0)
    turnover = (returns["carry_side"] - returns["previous_side"]).abs() * CONFIG["notional_leverage"]
    turnover_ok = np.allclose(returns["spot_turnover"].to_numpy(), turnover.to_numpy()) and np.allclose(
        returns["futures_turnover"].to_numpy(), turnover.to_numpy()
    )
    fee = turnover * (CONFIG["spot_vip0_fee"] + CONFIG["futures_vip0_taker_fee"])
    fee_ok = np.allclose(returns["trading_fee"].to_numpy(), fee.to_numpy())
    changed = returns["carry_side"] != returns["previous_side"]
    change_reason_ok = bool((returns.loc[changed, "previous_funding_rate"].abs() > threshold).all())
    return {
        "previous_shift_1": bool(previous_ok),
        "side_reconstructed": bool(side_ok),
        "turnover_formula": bool(turnover_ok),
        "fee_formula": bool(fee_ok),
        "change_reason": change_reason_ok,
    }


def audit_table(audit: dict[str, bool]) -> str:
    rows = [
        ["上一期资金费率", "`previous_funding_rate = funding_rate.shift(1)`", audit["previous_shift_1"]],
        ["仓位状态机", "逐行重建 carry_side，输入只有 previous_funding_rate 和上一行 side", audit["side_reconstructed"]],
        ["换手计算", "`5x * abs(current_side - previous_side)`", audit["turnover_formula"]],
        ["VIP0 手续费", "`spot_turnover * 0.10% + futures_turnover * 0.05%`", audit["fee_formula"]],
        ["换边原因", "所有换边都发生在上一期资金费率越过 ±0.03% 后", audit["change_reason"]],
    ]
    return table(
        ["审计项", "检查内容", "结果"],
        [[a, html.escape(b).replace("`", "<code>", 1).replace("`", "</code>", 1), f"<span class=\"{'pass' if ok else 'fail'}\">{'PASS' if ok else 'FAIL'}</span>"] for a, b, ok in rows],
    )


def last_rows_table(returns: pd.DataFrame, n: int = 24) -> str:
    rows = []
    for _, row in returns.tail(n).iterrows():
        rows.append(
            "<tr>"
            f"<td>{row['funding_time'].strftime('%Y-%m-%d %H:%M')}</td>"
            f"<td>{pct(row['funding_rate'])}</td>"
            f"<td>{html.escape(row['position_label'])}</td>"
            f"<td>{pct(row['gross_return'])}</td>"
            f"<td>{row['spot_turnover']:.1f}x</td>"
            f"<td>{row['futures_turnover']:.1f}x</td>"
            f"<td>{pct(row['trading_fee'])}</td>"
            f"<td>{pct(row['net_return'])}</td>"
            f"<td>{money(row['equity'])}</td>"
            "</tr>"
        )
    return (
        "<table><thead><tr><th>Funding Time UTC</th><th>Actual Funding</th><th>Position Set From Previous Funding</th>"
        "<th>Gross Return</th><th>Spot Turnover</th><th>Futures Turnover</th><th>VIP0 Trading Fee</th><th>Net Return</th><th>Equity</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def render_report(funding: pd.DataFrame, returns: pd.DataFrame, metrics: list[Metrics]) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    overall = metrics[-1]
    overall_sharpe_tag, overall_sharpe_class = goal_tag(overall.sharpe > 2)
    overall_cagr_tag, overall_cagr_class = goal_tag(overall.cagr > 0.30)
    period_goal = all(m.sharpe > 2 and m.cagr > 0.30 for m in metrics)
    period_goal_tag, period_goal_class = goal_tag(period_goal)
    report_time = pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    data_start = returns["funding_time"].iloc[0].strftime("%Y-%m-%d %H:%M UTC")
    data_end = returns["funding_time"].iloc[-1].strftime("%Y-%m-%d %H:%M UTC")
    stats = risk_stats(returns)
    segments = build_holding_segments(returns)
    yearly_html, yearly_chart = yearly_table(returns)
    audit = no_lookahead_audit(funding, returns)
    active_segments = segments[segments["side"] != 0]
    avg_holding = hours_text(float(active_segments["hours"].mean())) if not active_segments.empty else "无"
    median_holding = hours_text(float(active_segments["hours"].median())) if not active_segments.empty else "无"

    html_doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>TiaBTC 资金费率反身性策略回测审计报告</title>
  <style>
    :root {{ --text:#111827; --muted:#6b7280; --line:#e5e7eb; --panel:#fff; --bg:#f8fafc; --good:#166534; --bad:#991b1b; --warn:#92400e; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; background:var(--bg); color:var(--text); font:14px/1.58 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; }}
    main {{ max-width:1120px; margin:0 auto; padding:28px 18px 56px; }}
    h1 {{ margin:0; font-size:28px; }}
    h2 {{ margin:26px 0 10px; font-size:18px; }}
    h3 {{ margin:18px 0 8px; font-size:15px; }}
    p {{ margin:8px 0; }}
    code {{ background:#f3f4f6; border:1px solid #e5e7eb; border-radius:4px; padding:1px 4px; }}
    .muted {{ color:var(--muted); }}
    .cards {{ display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:10px; margin:18px 0; }}
    .card, section {{ background:var(--panel); border:1px solid var(--line); border-radius:8px; }}
    .card {{ padding:12px; min-height:78px; }}
    .card span {{ display:block; color:var(--muted); font-size:12px; }}
    .card strong {{ display:block; font-size:21px; margin-top:4px; }}
    section {{ padding:16px; margin:14px 0; overflow-x:auto; }}
    table {{ width:100%; border-collapse:collapse; font-size:13px; }}
    th, td {{ border-bottom:1px solid var(--line); padding:8px 7px; text-align:left; vertical-align:top; }}
    th {{ background:#f9fafb; color:#374151; }}
    .notice {{ padding:10px 12px; border-left:4px solid var(--warn); background:#fff7ed; margin:14px 0; }}
    .pass {{ color:var(--good); font-weight:700; }}
    .fail {{ color:var(--bad); font-weight:700; }}
    .chart {{ overflow-x:auto; border:1px solid var(--line); border-radius:8px; margin-top:10px; }}
    ul {{ padding-left:20px; }}
    .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; }}
    .mini {{ color:var(--muted); font-size:12px; }}
    .toc a {{ display:inline-block; margin:0 10px 6px 0; color:#1d4ed8; text-decoration:none; }}
    .toc a:hover {{ text-decoration:underline; }}
    .nowrap {{ white-space:nowrap; }}
    td:first-child, th:first-child {{ white-space:nowrap; }}
    @media (max-width:920px) {{ .grid2 {{ grid-template-columns:1fr; }} }}
    @media (max-width:820px) {{ .cards {{ grid-template-columns:1fr; }} }}
  </style>
</head>
<body>
<main>
  <h1>TiaBTC 资金费率反身性策略回测审计报告</h1>
  <p class="muted">生成时间：{report_time} · 数据：Binance BTCUSDT 永续资金费率 · 范围：{data_start} 到 {data_end}</p>
  <div class="notice">这是一份研究回测，不是投资建议。本版已按 Binance VIP0 风格逐笔扣交易费：现货 0.10%，U 本位永续 taker 0.05%，不使用 BNB 折扣。策略刻意只统计 delta-neutral funding carry 的资金费率收入，不把 BTC 方向涨跌收益计入；仍未建模借币可得性、基差漂移、爆仓、保证金折扣、交易所宕机、税费、滑点、买卖价差和执行失败。</div>

  <section class="toc">
    <strong>目录：</strong>
    <a href="#rules">规则</a>
    <a href="#clock">决策时点</a>
    <a href="#audit">无未来函数审计</a>
    <a href="#periods">分段结果</a>
    <a href="#deep">总体统计</a>
    <a href="#distribution">利润分布</a>
    <a href="#holding">持仓统计</a>
    <a href="#tops">Top 盈亏</a>
    <a href="#yearly">年度/方向</a>
    <a href="#latest">最近事件</a>
  </section>

  <div class="cards">
    <div class="card"><span>总体最终权益</span><strong>{money(overall.final_equity)}</strong></div>
    <div class="card"><span>总体 CAGR</span><strong>{pct(overall.cagr)}</strong></div>
    <div class="card"><span>总体 Sharpe</span><strong>{num(overall.sharpe)}</strong></div>
    <div class="card"><span>总体最大回撤</span><strong>{pct(overall.max_drawdown)}</strong></div>
    <div class="card"><span>目标：Sharpe &gt; 2</span><strong class="{overall_sharpe_class}">{overall_sharpe_tag}</strong></div>
    <div class="card"><span>目标：CAGR &gt; 30%</span><strong class="{overall_cagr_class}">{overall_cagr_tag}</strong></div>
    <div class="card"><span>所有指定区间达标</span><strong class="{period_goal_class}">{period_goal_tag}</strong></div>
    <div class="card"><span>无未来函数审计</span><strong class="{'pass' if all(audit.values()) else 'fail'}">{'PASS' if all(audit.values()) else 'FAIL'}</strong></div>
    <div class="card"><span>名义杠杆</span><strong>{CONFIG['notional_leverage']:.1f}x</strong></div>
    <div class="card"><span>平均持仓</span><strong>{avg_holding}</strong></div>
    <div class="card"><span>中位持仓</span><strong>{median_holding}</strong></div>
    <div class="card"><span>换边次数</span><strong>{int(stats['switches']):,}</strong></div>
  </div>

  <section id="rules">
    <h2>策略规则</h2>
    <ul>
      <li>上一期资金费率高于 <code>+{pct(CONFIG['funding_entry_threshold'])}</code>：下一期持有 <code>多现货 / 空永续</code>，收取正资金费率。</li>
      <li>上一期资金费率低于 <code>-{pct(CONFIG['funding_entry_threshold'])}</code>：下一期持有 <code>空现货对冲 / 多永续</code>，收取负资金费率。</li>
      <li>上一期资金费率在阈值带内：维持现有方向，避免零轴附近反复换边导致手续费磨损。</li>
      <li>毛收益：<code>{CONFIG['notional_leverage']} * side * current_funding_rate</code>。</li>
      <li>VIP0 手续费：<code>spot_turnover * {pct(CONFIG['spot_vip0_fee'])} + futures_turnover * {pct(CONFIG['futures_vip0_taker_fee'])}</code>。</li>
      <li>单腿换手：<code>{CONFIG['notional_leverage']} * abs(current_side - previous_side)</code>。从正 carry 翻到负 carry 时，现货腿换手 <code>{CONFIG['notional_leverage'] * 2:.1f}x</code>，合约腿换手 <code>{CONFIG['notional_leverage'] * 2:.1f}x</code>。</li>
      <li>净收益：<code>gross_return - VIP0 trading fee</code>。</li>
      <li>信号只使用上一期资金费率。当前这期收到的资金费率不会用来决定当前仓位。</li>
    </ul>
  </section>

  <section id="clock">
    <h2>资金费率周期与决策时点</h2>
    <p>本策略使用的是 Binance BTCUSDT 永续资金费率事件，不是日线，也不是 4H K 线。当前数据中资金费率每 <strong>8 小时</strong> 结算一次，典型时间为 UTC 00:00、08:00、16:00。</p>
    <p>回测里的每一行 <code>funding_time = T</code>，收益使用的是 <code>T</code> 时刻结算的资金费率；但仓位方向 <code>carry_side(T)</code> 来自上一条事件 <code>T-8h</code> 的资金费率。也就是说，<strong>不是用当天/当前这条资金费率决定当天/当前这条收益</strong>，而是“本次资金费率结算后，决定下一次 8 小时资金费率事件的仓位”。</p>
    <p>例子：UTC 08:00 这一行的仓位由 UTC 00:00 的资金费率决定；UTC 08:00 的资金费率只用于计算 08:00 这一笔收益，然后才可能影响 UTC 16:00 的仓位。</p>
  </section>

  <section>
    <h2>为什么这仍然对应 TiaBTC 的思路</h2>
    <p>这里没有把主观画线硬塞进量化规则，而是抽取他反复强调的一个可检验点：资金费率代表拥挤方向，拥挤的一侧会付费，极端拥挤往往能持续一段时间。策略把这个观察改写成市场中性的 carry 规则：不预测 BTC 方向，只在资金费率足够拥挤时站到收钱的一侧，并用阈值减少手续费磨损。</p>
  </section>

  <section id="audit">
    <h2>无未来函数审计</h2>
    <p class="muted">我把审计做成了可复现断言。下面每一项都由脚本重新计算，而不是口头说明。</p>
    {audit_table(audit)}
    <ul>
      <li><code>previous_funding_rate = funding_rate.shift(1)</code>，信号天然延迟一条资金费率事件。</li>
      <li><code>carry_side</code> 用顺序状态机逐行生成，输入只有上一期资金费率和上一行仓位。</li>
      <li>当前事件的 <code>funding_rate</code> 只进入收益计算，不进入当前仓位决策。</li>
      <li>没有用未来收益拟合 rolling 参数；杠杆、手续费、阈值都是全区间固定常数。</li>
      <li>指定的四个统计区间都从区间内空仓重新计算，避免跨区间带仓抬高分段结果。</li>
    </ul>
  </section>

  <section id="periods">
    <h2>分段回测结果</h2>
    {metrics_table(metrics)}
  </section>

  <section id="deep">
    <h2>总体统计指标</h2>
    {stats_table(stats)}
  </section>

  <section>
    <h2>各区间深度指标</h2>
    {period_deep_table(funding)}
  </section>

  <section>
    <h2>权益曲线</h2>
    <div class="chart">{sampled_chart(returns, 'equity', stroke='#2563eb')}</div>
  </section>

  <section>
    <h2>回撤曲线</h2>
    <div class="chart">{sampled_chart(returns, 'drawdown', scale=100, stroke='#dc2626')}</div>
  </section>

  <section id="distribution">
    <h2>利润分布图</h2>
    <div class="grid2">
      <div>
        <h3>单事件净收益分布</h3>
        <p class="mini">每个样本是一条 8 小时资金费率事件，已经扣除 VIP0 手续费。</p>
        <div class="chart">{histogram_svg(returns['net_return'], bins=60, fill='#2563eb')}</div>
      </div>
      <div>
        <h3>持仓段收益分布</h3>
        <p class="mini">每个样本是一段连续同方向持仓，排除空仓段。</p>
        <div class="chart">{histogram_svg(active_segments['segment_return'] if not active_segments.empty else pd.Series(dtype=float), bins=20, fill='#16a34a')}</div>
      </div>
    </div>
  </section>

  <section id="holding">
    <h2>平均持仓与持仓段统计</h2>
    {holding_summary_table(segments)}
    <h3>最近持仓段</h3>
    {holding_segments_table(segments)}
  </section>

  <section id="tops">
    <h2>单笔最大盈亏 Top</h2>
    <div class="grid2">
      <div>
        <h3>单事件最大盈利 Top 10</h3>
        {top_events_table(returns, largest=True)}
      </div>
      <div>
        <h3>单事件最大亏损 Top 10</h3>
        {top_events_table(returns, largest=False)}
      </div>
    </div>
    <h2>持仓段最大盈亏 Top</h2>
    <div class="grid2">
      <div>
        <h3>持仓段最大盈利 Top 8</h3>
        {top_segments_table(segments, largest=True)}
      </div>
      <div>
        <h3>持仓段最大亏损 Top 8</h3>
        {top_segments_table(segments, largest=False)}
      </div>
    </div>
  </section>

  <section id="yearly">
    <h2>年度统计</h2>
    <div class="chart">{yearly_chart}</div>
    {yearly_html}
  </section>

  <section>
    <h2>按方向统计</h2>
    {direction_table(returns)}
  </section>

  <section id="latest">
    <h2>最近资金费率事件</h2>
    {last_rows_table(returns)}
  </section>

  <section>
    <h2>文件</h2>
    <ul>
      <li>脚本：<code>tiabtc_strategy/scripts/tiabtc_funding_carry_backtest.py</code></li>
      <li>逐事件收益 CSV：<code>tiabtc_strategy/data/tiabtc_funding_carry_returns.csv</code></li>
      <li>资金费率源数据：<code>tiabtc_strategy/data/btcusdt_funding.csv</code></li>
    </ul>
  </section>
</main>
</body>
</html>
"""
    OUT_REPORT.write_text(html_doc, encoding="utf-8")


def main() -> None:
    funding = load_funding()
    returns = build_returns(funding)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    returns.to_csv(OUT_RETURNS_CSV, index=False)
    metrics = [metrics_for_period(funding, *period) for period in PERIODS]
    render_report(funding, returns, metrics)
    print(f"Report: {OUT_REPORT}")
    for item in metrics:
        print(
            item.period,
            f"CAGR={pct(item.cagr)}",
            f"Sharpe={num(item.sharpe)}",
            f"MaxDD={pct(item.max_drawdown)}",
            f"Final={money(item.final_equity)}",
        )


if __name__ == "__main__":
    main()
