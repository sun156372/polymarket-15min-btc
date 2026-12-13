"""共享的三重障碍扫描器：触发、网格、汇总打印。Zenodo 与 A2 复用。"""
from __future__ import annotations

import numpy as np
from tb_core import simulate, summarize

GATES = (180, 240)
E_GRID = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40)
DTP = (0.10, 0.15, 0.20, 0.25)
DSL = (0.05, 0.10, 0.15)


def triggers(TOK, gate: float, drop: float | None, tol: float = 63.0, cooldown: float = 60.0):
    """60s 内 mid 跌幅达 drop（绝对值），stc>gate；同 token 60s 冷却。drop=None 为对照。"""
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
                if j < 0 or (t[i] - t[j]) > tol or not np.isfinite(mid[j]):
                    continue
                if mid[i] - mid[j] > drop:
                    continue
            if t[i] - last < cooldown:
                continue
            out.append((ti, i))
            last = t[i]
    return out


def run(TOK, tg, E, TP, SL, mode):
    return summarize([simulate(TOK[ti]["t"], TOK[ti]["bid"], TOK[ti]["ask"], i,
                               TOK[ti]["won"][i], E, TP, SL, mode=mode) for ti, i in tg])


def run_rel(TOK, tg, tp, sl):
    """taker 吃单，障碍相对入场价：TP=ask+tp，SL=ask-sl。"""
    outs = []
    for ti, i in tg:
        tk = TOK[ti]
        e = float(tk["ask"][i])
        if not np.isfinite(e) or e <= 0:
            continue
        outs.append(simulate(tk["t"], tk["bid"], tk["ask"], i, tk["won"][i],
                             e, e + tp, max(e - sl, 0.01), mode="taker"))
    return summarize(outs)


def fmt(tag: str, r: dict) -> str:
    if not r.get("n"):
        return f"{tag:<32} n=0（无成交）"
    return (f"{tag:<32} n={r['n']:>3} 成交={r.get('fill_rate', 0):5.1%} 胜率={r['win']:5.1%} "
            f"TP/SL/结算={r['p_tp']:.0%}/{r['p_sl']:.0%}/{r['p_settle']:.0%} "
            f"毛EV={r['ev_gross']:+.4f} 净EV={r['ev_net']:+.4f} "
            f"盈/亏={r['avg_win']:+.3f}/{r['avg_loss']:+.3f} R:R={r['rr']:.2f} "
            f"持有={r['hold']:.0f}s 滞后={r['lags']:.0f}s")


def grid(TOK, tg, min_n: int = 15):
    res = []
    for E in E_GRID:
        for d_tp in DTP:
            for d_sl in DSL:
                TP, SL = E + d_tp, E - d_sl
                if not (0 < SL < E < TP <= 1):
                    continue
                r = run(TOK, tg, E, round(TP, 4), round(SL, 4), "limit")
                if r.get("n", 0) >= min_n:
                    res.append((r["ev_net"], r["ev_gross"], E, TP, SL, r))
    res.sort(key=lambda x: -x[0])
    return res


def report(TOK, label: str, gate: int, drop: float, tol: float, topk: int = 10):
    tg = triggers(TOK, gate, drop, tol=tol)
    print(f"\n{'='*26} {label} | stc>{gate}s | 触发 {len(tg)} 次 {'='*26}")
    print("-- 你的两组参数（限价入场，障碍为绝对价位）--")
    for E, TP, SL, note in [(0.20, 0.40, 0.10, "2:1"), (0.30, 0.50, 0.15, "1.33:1")]:
        print(fmt(f"限价{E:.2f} TP{TP:.2f} SL{SL:.2f}({note})", run(TOK, tg, E, TP, SL, "limit")))
    print("-- 严格 2:1 家族（TP=2E, SL=E/2）--")
    for E in (0.15, 0.20, 0.25, 0.30, 0.35):
        print(fmt(f"限价{E:.2f} TP{2*E:.2f} SL{E/2:.2f}", run(TOK, tg, E, 2 * E, E / 2, "limit")))
    print("-- 市价吃单在触发价，障碍相对入场价 --")
    for tp, sl in [(0.20, 0.10), (0.15, 0.10), (0.10, 0.05)]:
        print(fmt(f"ask+{tp:.2f}/-{sl:.2f}", run_rel(TOK, tg, tp, sl)))
    print(f"-- 全网格净 EV 前 {topk}（n>=15）--")
    for ev_net, ev_gross, E, TP, SL, r in grid(TOK, tg)[:topk]:
        print(fmt(f"限价{E:.2f} TP{TP:.2f} SL{SL:.2f}", r))
    tgc = triggers(TOK, gate, None, tol=tol)
    print(f"-- 对照：无暴跌条件（随机时点）{len(tgc)} 次 --")
    print(fmt("对照 限价0.20 TP0.40 SL0.10", run(TOK, tgc, 0.20, 0.40, 0.10, "limit")))
    print(fmt("对照 ask+0.20/-0.10", run_rel(TOK, tgc, 0.20, 0.10)))
    return tg, grid(TOK, tg)
