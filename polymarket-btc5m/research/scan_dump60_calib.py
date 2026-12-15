"""Pass 2：把「胜率」换成「按成交价计的真实盈亏」，并做无暴跌对照组。

核心问题：暴跌一侧触发时 mid≈0.34、结算胜率 34% → 市场定价精确（无 alpha）；
        若 mid≈0.34 而胜率 45% → 才是真错价。
第二个问题：60 秒反弹是否兑现成钱——买入要付 ask，卖出只能拿 bid。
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
btc = btc[(btc.n_bid > 0) & (btc.n_ask > 0)]
btc = btc.sort_values(["market_slug", "token_id", "captured_at"]).reset_index(drop=True)
DAYS = (btc.captured_at.max() - btc.captured_at.min()).total_seconds() / 86400

rows = []
for _, g in btc.groupby(["market_slug", "token_id"], sort=False):
    g = g.reset_index(drop=True)
    t = (g.captured_at - g.captured_at.min()).dt.total_seconds().to_numpy().astype(np.int64)
    n = len(g)
    mid = g.mid.to_numpy(float)
    bid = g.best_bid.to_numpy(float)
    ask = g.best_ask.to_numpy(float)
    lag60 = np.full(n, np.nan)
    fwd60 = np.full(n, np.nan)
    fwd_bid60 = np.full(n, np.nan)
    for i in range(n):
        j = int(np.searchsorted(t, t[i] - 60, side="right")) - 1
        if j >= 0 and (t[i] - t[j]) <= 63:
            lag60[i] = mid[j]
        k = int(np.searchsorted(t, t[i] + 60, side="left"))
        if k < n and (t[k] - t[i]) <= 63:
            fwd60[i] = mid[k]
            fwd_bid60[i] = bid[k]
    rows.append(pd.DataFrame({
        "market_slug": g.market_slug.values, "token_id": g.token_id.values, "ts": g.captured_at.values,
        "stc": g.seconds_to_close.values, "mid": mid, "bid": bid, "ask": ask,
        "spread": (ask - bid), "lag60": lag60, "fwd60": fwd60, "fwd_bid60": fwd_bid60,
        "won": g.is_winning_outcome.values.astype(bool)}))

s = pd.concat(rows, ignore_index=True)
s = s[s.lag60.notna()]
s["dmid60"] = s.mid - s.lag60
s["net_60s"] = s.fwd_bid60 - s.ask          # 买 ask 卖 bid 的 60s 往返
s["hold_pnl"] = s.won.astype(float) - s.ask  # 买入到结算
s["day"] = pd.to_datetime(s.ts).dt.date
BASE = s[(s.stc >= 60) & (s.stc <= 240) & (s.mid >= 0.05) & (s.mid <= 0.95)]
print(f"底池（60≤stc≤240, 0.05≤mid≤0.95）={len(BASE):,} 行 / {BASE.market_slug.nunique()} 市场 / {DAYS:.2f} 天")


def cool(c):
    c = c.sort_values(["market_slug", "token_id", "ts"]).copy()
    c["_gap"] = c.groupby(["market_slug", "token_id"])["ts"].diff().dt.total_seconds()
    return c[c["_gap"].isna() | (c["_gap"] >= 60)]


def block(c, title):
    e = cool(c)
    px = e.ask.to_numpy()
    print(f"\n【{title}】事件={len(e)} 市场={e.market_slug.nunique()} | 触发时 ask 均值={px.mean():.3f} 中位={np.median(px):.3f}")
    print(f"  结算胜率={e.won.mean():6.1%}   定价(ask)={px.mean():6.3f}   → 错价={e.won.mean()-px.mean():+.1%}")
    print(f"  60s 往返(买ask卖bid) 均值={e.net_60s.mean():+.4f} 中位={e.net_60s.median():+.4f} 正比例={(e.net_60s>0).mean():5.1%}")
    print(f"  持到结算(1-if win - ask) 均值={e.hold_pnl.mean():+.4f} 中位={e.hold_pnl.median():+.4f} 正比例={(e.hold_pnl>0).mean():5.1%}")
    print(f"  60s 后 mid 变化 均值={np.nanmean(e.fwd60-e.mid):+.4f} | 触发时 spread 中位={e.spread.median():.3f}")
    return e


print("\n" + "=" * 26 + " 对照：暴跌 vs 未暴跌（同价格带） " + "=" * 26)
e_drop = block(BASE[BASE.dmid60 <= -0.15], "暴跌组 dmid60<=-0.15")
e_ctrl = block(BASE[BASE.dmid60.abs() < 0.02], "对照组 |dmid60|<0.02")

print("\n" + "=" * 26 + " 按触发价 ask 分桶：定价准不准 " + "=" * 26)
e = cool(BASE[BASE.dmid60 <= -0.15])
e = e.assign(px_bucket=pd.cut(e.ask, [0.0, 0.20, 0.30, 0.40, 0.50, 0.70, 1.0],
                             labels=["<0.20", "0.20-0.30", "0.30-0.40", "0.40-0.50", "0.50-0.70", ">0.70"]))
print(f"{'ask 桶':>10} {'事件':>5} {'结算胜率':>8} {'错价(胜率-ask)':>14} {'60s往返均值':>12} {'持到结算均值':>12}")
for b, gg in e.groupby("px_bucket", observed=True):
    print(f"{str(b):>10} {len(gg):>5} {gg.won.mean():>7.1%} {gg.won.mean()-gg.ask.mean():>+13.1%} "
          f"{gg.net_60s.mean():>+12.4f} {gg.hold_pnl.mean():>+12.4f}")

print("\n" + "=" * 26 + " 分日事件数（是否扎堆） " + "=" * 26)
for d, gg in e.groupby("day"):
    print(f"  {d}: 事件={len(gg):>3} 市场={gg.market_slug.nunique():>2} 结算胜率={gg.won.mean():5.1%} "
          f"60s往返={gg.net_60s.mean():+.4f}")

print("\n" + "=" * 26 + " 跌幅强度 vs 兑现 " + "=" * 26)
print(f"{'跌幅档':>14} {'事件':>5} {'ask均值':>8} {'结算胜率':>8} {'错价':>8} {'60s往返':>9} {'正比例':>7}")
for lo, hi in [(-0.15, -0.10), (-0.20, -0.15), (-0.30, -0.20), (-1.01, -0.30)]:
    c = BASE[(BASE.dmid60 > lo) & (BASE.dmid60 <= hi) & (BASE.mid > 0.20)]
    if len(c) == 0:
        continue
    ee = cool(c)
    print(f"  ({lo:.2f},{hi:.2f}]".rjust(14), f"{len(ee):>5} {ee.ask.mean():>8.3f} {ee.won.mean():>7.1%} "
          f"{ee.won.mean()-ee.ask.mean():>+7.1%} {ee.net_60s.mean():>+9.4f} {(ee.net_60s>0).mean():>6.1%}")

print("\n" + "=" * 26 + " 无下限约束时的底池基准 " + "=" * 26)
b = cool(BASE)
print(f"  任意时刻买入（对照）: 事件={len(b)} 结算胜率={b.won.mean():.1%} 定价={b.ask.mean():.3f} "
      f"错价={b.won.mean()-b.ask.mean():+.1%} 60s往返={b.net_60s.mean():+.4f}")
