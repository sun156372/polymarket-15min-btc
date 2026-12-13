"""Zenodo 主源：三重障碍法（路径依赖止盈止损）验证 + 参数网格 + 无暴跌对照。

只看统计，不写任何实盘执行逻辑。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data_probe" / ".pylibs"))
sys.path.insert(0, str(ROOT / "data_source_probe"))
try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
except Exception:  # noqa: BLE001
    pass

import numpy as np
import pandas as pd
from tb_core import simulate, summarize

P = sorted((ROOT / "data_source_probe").rglob("updown_5m.parquet"))[0]
df = pd.read_parquet(P)
df["n_bid"] = df["bid_prices"].map(len)
df["n_ask"] = df["ask_prices"].map(len)
df["mid"] = (df["best_bid"] + df["best_ask"]) / 2
btc = df[(df.coin == "btc") & (df.contract_length == "5m") & (df.n_bid > 0) & (df.n_ask > 0)]
btc = btc.sort_values(["market_slug", "token_id", "captured_at"]).reset_index(drop=True)

TOK = []
for _, g in btc.groupby(["market_slug", "token_id"], sort=False):
    g = g.reset_index(drop=True)
    TOK.append(dict(
        slug=g.market_slug.iloc[0],
        t=(g.captured_at - g.captured_at.iloc[0]).dt.total_seconds().to_numpy(float),
        bid=g.best_bid.to_numpy(float), ask=g.best_ask.to_numpy(float),
        mid=g.mid.to_numpy(float), stc=g.seconds_to_close.to_numpy(float),
        won=g.is_winning_outcome.to_numpy(bool)))

print(f"token 序列 {len(TOK)} 条 / 市场 {btc.market_slug.nunique()} / 3.42 天")


def triggers(gate: float, drop: float | None):
    """返回 [(token_idx, row_idx)]，60s 冷却。drop=None 为对照组（无暴跌条件）。"""
    out = []
    for ti, tk in enumerate(TOK):
        t, mid, stc = tk["t"], tk["mid"], tk["stc"]
        n = len(t)
        last = -1e9
        for i in range(n):
            if stc[i] <= gate:
                continue
            if drop is not None:
                j = int(np.searchsorted(t, t[i] - 60, side="right")) - 1
                if j < 0 or (t[i] - t[j]) > 63:
                    continue
                if not np.isfinite(mid[j]):
                    continue
                if mid[i] - mid[j] > drop:
                    continue
            if t[i] - last < 60:
                continue
            out.append((ti, i))
            last = t[i]
    return out


def run(tg, E, TP, SL, mode):
    return summarize([simulate(TOK[ti]["t"], TOK[ti]["bid"], TOK[ti]["ask"], i,
                               TOK[ti]["won"][i], E, TP, SL, mode=mode) for ti, i in tg])


def row(tag, r):
    return (f"{tag:<34} n={r['n']:>3} 成交率={r.get('fill_rate',0):5.1%} 胜率={r.get('win',0):5.1%} "
            f"TP/SL/结算={r.get('p_tp',0):.0%}/{r.get('p_sl',0):.0%}/{r.get('p_settle',0):.0%} "
            f"毛EV={r.get('ev_gross',float('nan')):+.4f} 净EV={r.get('ev_net',float('nan')):+.4f} "
            f"平均盈/亏={r.get('avg_win',float('nan')):+.3f}/{r.get('avg_loss',float('nan')):+.3f} "
            f"R:R={r.get('rr',float('nan')):.2f} 持有={r.get('hold',float('nan')):.0f}s 滞={r.get('lags',float('nan')):.0f}s")


for gate in (180, 240):
    tg = triggers(gate, -0.15)
    print(f"\n{'='*30} gate stc>{gate}s：暴跌触发 {len(tg)} 次 {'='*30}")

    print("\n-- (1) 你指定的两组参数 --")
    for E, TP, SL, note in [(0.20, 0.40, 0.10, "2:1"), (0.30, 0.50, 0.15, "1.33:1")]:
        for mode in ("limit", "taker"):
            r = run(tg, E, TP, SL, mode)
            print(row(f"E{E:.2f} TP{TP:.2f} SL{SL:.2f} {mode}({note})", r))

    print("\n-- (2) 严格 2:1 家族（TP=2E, SL=E/2）--")
    for E in (0.15, 0.20, 0.25, 0.30, 0.35):
        r = run(tg, E, round(2 * E, 4), round(E / 2, 4), "limit")
        print(row(f"E{E:.2f} TP{2*E:.2f} SL{E/2:.2f} limit", r))

    print("\n-- (3) 入场/止盈/止损全网格：净EV 前 12（n>=15）--")
    res = []
    for E in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40):
        for d_tp in (0.10, 0.15, 0.20, 0.25):
            for d_sl in (0.05, 0.10, 0.15):
                TP, SL = E + d_tp, E - d_sl
                if not (0 < SL < E < TP <= 1):
                    continue
                r = run(tg, E, round(TP, 4), round(SL, 4), "limit")
                if r.get("n", 0) >= 15:
                    res.append((r["ev_net"], E, TP, SL, r))
    res.sort(key=lambda x: -x[0])
    for ev, E, TP, SL, r in res[:12]:
        print(row(f"E{E:.2f} TP{TP:.2f} SL{SL:.2f} limit", r))

    print("\n-- (4) taker 吃单 + 相对障碍（E=触发时ask）--")
    for tp, sl in [(0.20, 0.10), (0.15, 0.10), (0.10, 0.05)]:
        outs = []
        for ti, i in tg:
            tk = TOK[ti]
            e = tk["ask"][i]
            if not np.isfinite(e) or e <= 0:
                continue
            outs.append(simulate(tk["t"], tk["bid"], tk["ask"], i, tk["won"][i],
                                 float(e), float(e + tp), float(max(e - sl, 0.01)), mode="taker"))
        print(row(f"ask+{tp:.2f}/-{sl:.2f} taker", summarize(outs)))

    print("\n-- (5) 0.40–0.70 段（taker，+0.20/-0.10）--")
    outs = []
    for ti, i in tg:
        tk = TOK[ti]
        e = tk["ask"][i]
        if not (0.40 <= e < 0.70) or not np.isfinite(e):
            continue
        outs.append(simulate(tk["t"], tk["bid"], tk["ask"], i, tk["won"][i],
                             float(e), float(e + 0.20), float(e - 0.10), mode="taker"))
    print(row("ask∈[0.40,0.70) +0.20/-0.10", summarize(outs)))
    if outs:
        es = [o.entry for o in outs if o.reason in ("TP", "SL", "SETTLE")]
        if es:
            print(f"    该段实际入场价均值={np.mean(es):.3f} 中位={np.median(es):.3f}")

    print("\n-- (6) 对照组：同样障碍，但无暴跌条件（随机时点入场）--")
    tgc = triggers(gate, None)
    print(f"   对照组触发 {len(tgc)} 次")
    for E, TP, SL in [(0.20, 0.40, 0.10)]:
        print(row(f"对照 E{E:.2f} TP{TP:.2f} SL{SL:.2f} limit", run(tgc, E, TP, SL, "limit")))
    outs = []
    for ti, i in tgc:
        tk = TOK[ti]
        e = tk["ask"][i]
        if not np.isfinite(e) or e <= 0:
            continue
        outs.append(simulate(tk["t"], tk["bid"], tk["ask"], i, tk["won"][i],
                             float(e), float(e + 0.20), float(max(e - 0.10, 0.01)), mode="taker"))
    print(row("对照 ask+0.20/-0.10 taker", summarize(outs)))
