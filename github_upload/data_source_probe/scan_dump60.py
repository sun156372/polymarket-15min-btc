"""临时扫描（只读，不落盘）：60 秒窗口「深度洗盘」形态在 BTC 5m 主源上的频次与胜率。

用户口径（m00386）：
  1. 窗口 60s：mid_t - mid_{t-60}
  2. 大幅下跌：-0.10 / -0.15 / -0.20（绝对点位 与 相对百分比 两套都算）
  3. 绝对价格下限：mid_t > 0.15 / 0.20 / 0.25，并考察过去 60s 最低点 min_mid

指标：信号数、冷却后事件数、最终结算胜率、60s 内反弹胜率(MFE>=0.05)、平均/中位反弹幅度。
注意：不写任何交易执行逻辑，不做仓位/止损，只出统计。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data_probe" / ".pylibs"))
try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
except Exception:  # noqa: BLE001
    pass

import numpy as np
import pandas as pd

P = sorted((ROOT / "data_source_probe").rglob("updown_5m.parquet"))[0]
df = pd.read_parquet(P)
df["n_bid"] = df["bid_prices"].map(len)
df["n_ask"] = df["ask_prices"].map(len)
df["mid"] = (df["best_bid"] + df["best_ask"]) / 2
df["spread"] = df["best_ask"] - df["best_bid"]
btc = df[(df.coin == "btc") & (df.contract_length == "5m")].copy()
btc = btc.sort_values(["market_slug", "token_id", "captured_at"]).reset_index(drop=True)
print(f"BTC 5m 行={len(btc):,} 市场={btc.market_slug.nunique()} 时间 "
      f"{btc.captured_at.min()} → {btc.captured_at.max()}")
DAYS = (btc.captured_at.max() - btc.captured_at.min()).total_seconds() / 86400
print(f"跨度={DAYS:.2f} 天 | 两侧齐备行={((btc.n_bid > 0) & (btc.n_ask > 0)).mean():.1%}")

# ---------------- 组内：60s 回溯 / 60s 前瞻 ----------------
out = []
for _, g in btc.groupby(["market_slug", "token_id"], sort=False):
    g = g.reset_index(drop=True)
    t = (g.captured_at - g.captured_at.min()).dt.total_seconds().to_numpy().astype(np.int64)
    v = g.mid.to_numpy(dtype=float)
    n = len(g)
    lag60 = np.full(n, np.nan)
    dt60 = np.full(n, np.nan)
    min60 = np.full(n, np.nan)
    mfe60 = np.full(n, np.nan)
    mae60 = np.full(n, np.nan)
    for i in range(n):
        # t-60 之前最近的观测（容差 3s）
        j = int(np.searchsorted(t, t[i] - 60, side="right")) - 1
        if j >= 0 and (t[i] - t[j]) <= 63:
            lag60[i] = v[j]
            dt60[i] = t[i] - t[j]
        lo = int(np.searchsorted(t, t[i] - 60, side="left"))
        seg = v[lo:i + 1]
        seg = seg[~np.isnan(seg)]
        if len(seg):
            min60[i] = seg.min()
        hi = int(np.searchsorted(t, t[i] + 60, side="right"))
        fut = v[i + 1:hi]
        fut = fut[~np.isnan(fut)]
        if len(fut):
            mfe60[i] = np.max(fut) - v[i]
            mae60[i] = v[i] - np.min(fut)
    g2 = g[["market_slug", "captured_at", "outcome", "token_id", "mid", "spread", "n_bid", "n_ask",
            "seconds_to_close", "is_winning_outcome", "winner"]].copy()
    g2["mid_lag60"] = lag60
    g2["dt60"] = dt60
    g2["min60"] = min60
    g2["mfe60"] = mfe60
    g2["mae60"] = mae60
    out.append(g2)

s = pd.concat(out, ignore_index=True)
s["dmid60"] = s.mid - s.mid_lag60
s["ret60"] = s.mid / s.mid_lag60 - 1
s = s[(s.n_bid > 0) & (s.n_ask > 0) & s.dmid60.notna()]
print(f"可用样本（两侧齐备且有 t-60 观测）={len(s):,} 行 | t-60 容差内命中率={s.dt60.notna().mean():.1%}"
      f" | dt60 中位={s.dt60.median():.0f}s")


def cool(c, key=("market_slug", "outcome")):
    c = c.sort_values(["market_slug", "outcome", "captured_at"]).copy()
    c["_gap"] = c.groupby(["market_slug", "outcome"])["captured_at"].diff().dt.total_seconds()
    return c[c["_gap"].isna() | (c["_gap"] >= 60)]


def stats(mask):
    c = s[mask]
    e = cool(c)
    rev = e.mfe60 >= 0.05
    return dict(rows=len(c), events=len(e), mk=e.market_slug.nunique(),
                ev_day=len(e) / DAYS if DAYS else np.nan,
                settle=e.is_winning_outcome.mean() if len(e) else np.nan,
                rev_wr=rev.mean() if len(e) else np.nan,
                mfe=e.mfe60.mean() if len(e) else np.nan,
                mfe_med=e.mfe60.median() if len(e) else np.nan,
                mae=e.mae60.mean() if len(e) else np.nan,
                stc=e.seconds_to_close.median() if len(e) else np.nan)


print("\n" + "=" * 30 + " 任务一：跌幅 × 价格下限 网格 " + "=" * 30)
for label, col, thrs in [("绝对点位 dmid60", "dmid60", (-0.10, -0.15, -0.20)),
                         ("相对百分比 ret60", "ret60", (-0.10, -0.15, -0.20))]:
    print(f"\n【{label}】")
    print(f"{'跌幅阈值':>10} {'下限 mid>':>10} {'行数':>6} {'事件':>5} {'市场':>4} {'事件/天':>7} "
          f"{'结算胜率':>8} {'60s反弹胜率':>10} {'平均反弹':>8} {'中位反弹':>8} {'中位stc':>7}")
    for thr in thrs:
        for floor in (0.15, 0.20, 0.25):
            m = (s[col] <= thr) & (s.mid > floor)
            r = stats(m)
            print(f"{thr:>10.2f} {floor:>10.2f} {r['rows']:>6} {r['events']:>5} {r['mk']:>4} "
                  f"{r['ev_day']:>7.2f} {r['settle']:>7.1%} {r['rev_wr']:>9.1%} "
                  f"{r['mfe']:>8.3f} {r['mfe_med']:>8.3f} {r['stc']:>6.0f}s")

print("\n" + "=" * 30 + " 任务二：影子底线（min_mid 分布） " + "=" * 30)
for label, col, thr in [("绝对点位 -0.15", "dmid60", -0.15), ("相对百分比 -15%", "ret60", -0.15)]:
    c = s[(s[col] <= thr)]
    print(f"\n【{label}】暴跌信号 n={len(c):,}（未加价格下限）")
    print("  min_mid 分位: " + "  ".join(
        f"p{int(q*100)}={c.min60.quantile(q):.3f}" for q in (.05, .10, .20, .25, .50, .75)))
    print("  mid_t 分位:   " + "  ".join(
        f"p{int(q*100)}={c.mid.quantile(q):.3f}" for q in (.05, .10, .20, .25, .50, .75)))
    e = cool(c)
    e = e.assign(bucket=pd.cut(e.min60, [-0.001, 0.02, 0.05, 0.10, 0.15, 0.20, 1.0],
                               labels=["0-0.02", "0.02-0.05", "0.05-0.10", "0.10-0.15", "0.15-0.20", ">0.20"]))
    print(f"  按 min_mid 分桶（冷却后事件 {len(e)} 个）:")
    print(f"    {'min_mid 桶':>12} {'事件':>5} {'结算胜率':>8} {'60s反弹胜率':>10} {'平均反弹':>8}")
    for b, gg in e.groupby("bucket", observed=True):
        print(f"    {str(b):>12} {len(gg):>5} {gg.is_winning_outcome.mean():>7.1%} "
              f"{(gg.mfe60 >= 0.05).mean():>9.1%} {gg.mfe60.mean():>8.3f}")

print("\n" + "=" * 30 + " 任务三：-15% 且 mid>0.20 的频次 " + "=" * 30)
for label, col, thr, floor in [("绝对 -0.15 点 & mid>0.20", "dmid60", -0.15, 0.20),
                               ("相对 -15% & mid>0.20", "ret60", -0.15, 0.20),
                               ("绝对 -0.15 点 & mid>0.25", "dmid60", -0.15, 0.25),
                               ("相对 -15% & mid>0.25", "ret60", -0.15, 0.25)]:
    e = cool(s[(s[col] <= thr) & (s.mid > floor)])
    r = stats((s[col] <= thr) & (s.mid > floor))
    print(f"  {label:<26} 行={r['rows']:>5} 事件={r['events']:>4} 市场={r['mk']:>2} "
          f"事件/天={r['ev_day']:5.2f} 每市场={r['events']/max(r['mk'],1):4.2f} "
          f"结算={r['settle']:5.1%} 反弹={r['rev_wr']:5.1%} 中位stc={r['stc']:.0f}s")
print(f"\n  参考：BTC 5m 市场总数={btc.market_slug.nunique()}，折合 {btc.market_slug.nunique()/DAYS:.1f} 市场/天")

print("\n" + "=" * 30 + " 附：口径敏感性（跌幅与下限同时变） " + "=" * 30)
e = cool(s[(s.dmid60 <= -0.15) & (s.mid > 0.20)])
print("  -0.15&>0.20 事件的方向分布:", e.outcome.value_counts().to_dict())
print("  这些事件的 spread 中位: %.3f | min60 中位: %.3f | 到期剩余秒数分位: p10=%.0f p50=%.0f p90=%.0f"
      % (e.spread.median(), e.min60.median(), e.seconds_to_close.quantile(.1),
         e.seconds_to_close.median(), e.seconds_to_close.quantile(.9)))
print("  MFE60 分位: " + "  ".join(f"p{int(q*100)}={e.mfe60.quantile(q):.3f}" for q in (.25, .50, .75, .90)))
print("  MAE60 分位: " + "  ".join(f"p{int(q*100)}={e.mae60.quantile(q):.3f}" for q in (.25, .50, .75, .90)))
