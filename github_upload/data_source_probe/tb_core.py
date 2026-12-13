"""三重障碍（Triple Barrier）核心：路径依赖的止盈/止损模拟。

语义（与用户手动作法一致）：
  - 触发：60s 内 mid 跌幅达阈值，且剩余秒数 > gate（开盘初期）
  - 入场：limit 挂在 E（ask≤E 即成交，付 ask）；或 taker 直接吃 ask
  - 止盈：bid >= TP → 以 TP 卖出（保守）
  - 止损：bid <= SL → 以该 tick 的 bid 卖出（穿价按实际价，保守）
  - 同一 tick 同时触及 → 判止损（保守）
  - 到期未触及 → 按结算 1/0 了结
费用：Polymarket 加密 5m taker 费近似 C × feeRate × p × (1-p)，默认 feeRate=0.07。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FEE_RATE = 0.07


def fee(p: float, rate: float = FEE_RATE) -> float:
    p = min(max(p, 0.0), 1.0)
    return rate * p * (1.0 - p)


@dataclass
class Trade:
    reason: str = ""
    entry: float = np.nan
    exit: float = np.nan
    pnl_gross: float = np.nan
    pnl_net: float = np.nan
    hold_s: float = np.nan
    fill_lag: float = np.nan


def simulate(
    t: np.ndarray,
    bid: np.ndarray,
    ask: np.ndarray,
    i: int,
    won: bool,
    E: float,
    TP: float,
    SL: float,
    mode: str = "limit",
    fee_rate: float = FEE_RATE,
) -> Trade | None:
    n = len(t)
    if not (SL < E < TP):
        return None

    if mode == "taker":
        if not np.isfinite(ask[i]) or ask[i] <= 0:
            return None
        entry = float(ask[i])
        j0 = i
        fill_lag = 0.0
        if entry >= TP or entry <= SL:
            return None
    else:
        j0 = -1
        for k in range(i, n):
            a = ask[k]
            if np.isfinite(a) and a <= E:
                j0 = k
                break
        if j0 < 0:
            return Trade(reason="NOFILL")
        entry = float(ask[j0])
        fill_lag = float(t[j0] - t[i])

    exit_px = np.nan
    reason = "SETTLE"
    k_end = None
    for k in range(j0, n):
        b = bid[k]
        if not np.isfinite(b):
            continue
        if b <= SL:
            exit_px, reason, k_end = float(b), "SL", k
            break
        if b >= TP:
            exit_px, reason, k_end = float(TP), "TP", k
            break
    hold = float(t[k_end] - t[j0]) if k_end is not None else float(t[-1] - t[j0])
    if reason == "SETTLE":
        exit_px = 1.0 if won else 0.0

    gross = exit_px - entry
    net = gross - fee(entry, fee_rate) - fee(exit_px if exit_px > 0 else entry, fee_rate)
    return Trade(reason=reason, entry=entry, exit=exit_px, pnl_gross=gross,
                 pnl_net=net, hold_s=hold, fill_lag=fill_lag)


def summarize(trades: list[Trade]) -> dict:
    ok = [x for x in trades if x is not None and x.reason in ("TP", "SL", "SETTLE")]
    if not ok:
        return dict(n=0, n_trigger=len(trades), fill_rate=0.0)
    g = np.array([x.pnl_gross for x in ok])
    nt = np.array([x.pnl_net for x in ok])
    wins = nt > 0
    aw = nt[nt > 0].mean() if (nt > 0).any() else np.nan
    al = nt[nt <= 0].mean() if (nt <= 0).any() else np.nan
    return dict(
        n=len(ok), n_trigger=len(trades), fill_rate=len(ok) / max(len(trades), 1),
        win=float(wins.mean()),
        ev_gross=float(g.mean()), ev_net=float(nt.mean()),
        avg_win=float(aw) if np.isfinite(aw) else np.nan,
        avg_loss=float(al) if np.isfinite(al) else np.nan,
        rr=float(abs(aw / al)) if np.isfinite(aw) and np.isfinite(al) and al != 0 else np.nan,
        p_tp=float(np.mean([x.reason == "TP" for x in ok])),
        p_sl=float(np.mean([x.reason == "SL" for x in ok])),
        p_settle=float(np.mean([x.reason == "SETTLE" for x in ok])),
        hold=float(np.mean([x.hold_s for x in ok])),
        lags=float(np.mean([x.fill_lag for x in ok])),
    )
