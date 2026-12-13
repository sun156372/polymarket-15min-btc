"""Pass 3：给关键结论配置信区间，避免把小样本点估计当成定论。"""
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
btc = df[(df.coin == "btc") & (df.contract_length == "5m") & (df.n_bid > 0) & (df.n_ask > 0)]
btc = btc.sort_values(["market_slug", "token_id", "captured_at"]).reset_index(drop=True)

rows = []
for _, g in btc.groupby(["market_slug", "token_id"], sort=False):
    g = g.reset_index(drop=True)
    t = (g.captured_at - g.captured_at.min()).dt.total_seconds().to_numpy().astype(np.int64)
    n = len(g)
    mid = g.mid.to_numpy(float)
    bid = g.best_bid.to_numpy(float)
    ask = g.best_ask.to_numpy(float)
    lag60 = np.full(n, np.nan)
    fb = np.full(n, np.nan)
    fa = np.full(n, np.nan)
    for i in range(n):
        j = int(np.searchsorted(t, t[i] - 60, side="right")) - 1
        if j >= 0 and (t[i] - t[j]) <= 63:
            lag60[i] = mid[j]
        k = int(np.searchsorted(t, t[i] + 60, side="left"))
        if k < n and (t[k] - t[i]) <= 63:
            fb[i] = bid[k]
            fa[i] = ask[k]
    rows.append(pd.DataFrame({
        "market_slug": g.market_slug.values, "token_id": g.token_id.values, "ts": g.captured_at.values,
        "stc": g.seconds_to_close.values, "mid": mid, "bid": bid, "ask": ask,
        "lag60": lag60, "fwd_bid": fb, "fwd_ask": fa,
        "won": g.is_winning_outcome.values.astype(bool)}))

s = pd.concat(rows, ignore_index=True).dropna(subset=["lag60"]).reset_index(drop=True)
s["dmid60"] = s.mid - s.lag60
s["rt"] = s.fwd_bid - s.ask
s["hold"] = s.won.astype(float) - s.ask
base = s[(s.stc >= 60) & (s.stc <= 240) & (s.mid >= 0.05) & (s.mid <= 0.95)].copy()


def cool(c):
    c = c.sort_values(["market_slug", "token_id", "ts"]).copy()
    c["_gap"] = c.groupby(["market_slug", "token_id"])["ts"].diff().dt.total_seconds()
    return c[c["_gap"].isna() | (c["_gap"] >= 60)]


def ci(x, label, n_boot=4000, seed=7):
    x = np.asarray(pd.Series(x).dropna(), float)
    if len(x) == 0:
        return
    rng = np.random.default_rng(seed)
    bs = rng.choice(x, (n_boot, len(x)), replace=True).mean(axis=1)
    print(f"  {label:<26} n={len(x):>4} 均值={x.mean():+.4f} "
          f"95%CI=[{np.quantile(bs, .025):+.4f}, {np.quantile(bs, .975):+.4f}] "
          f"| 正比例={(x > 0).mean():5.1%}")


e = cool(base[base.dmid60 <= -0.15])
print("=== 暴跌组（dmid60<=-0.15, 60<=stc<=240, 0.05<=mid<=0.95）===")
ci(e.rt, "60s 往返净收益")
ci(e.hold, "持到结算净收益")
ci(e.won.astype(float), "结算胜率")
print(f"  触发 ask 均值={e.ask.mean():.3f} | 60s 内 mid 变化均值={(e.mid*0+e.mid).pipe(lambda _: 0) if False else (e.rt).mean():+.4f}")

# 胜率 vs 定价 的配对差
d = e.won.astype(float) - e.ask
rng = np.random.default_rng(11)
bs = rng.choice(d, (4000, len(d)), replace=True).mean(axis=1)
print(f"  错价(结算胜率-ask) 配对差均值={d.mean():+.4f} 95%CI=[{np.quantile(bs, .025):+.4f}, {np.quantile(bs, .975):+.4f}]")

print("\n=== 分价格带（暴跌组内）===")
for lo, hi, nm in [(0.0, 0.30, "<0.30"), (0.30, 0.40, "0.30-0.40"), (0.40, 0.70, "0.40-0.70"), (0.70, 1.01, ">0.70")]:
    c = e[(e.ask >= lo) & (e.ask < hi)]
    if len(c) < 5:
        print(f"  {nm:<10} n={len(c):>3} 样本过少，不做推断")
        continue
    dd = c.won.astype(float) - c.ask
    b2 = rng.choice(dd, (4000, len(dd)), replace=True).mean(axis=1)
    print(f"  {nm:<10} n={len(c):>3} 胜率={c.won.mean():5.1%} ask={c.ask.mean():.3f} "
          f"错价={dd.mean():+.3f} CI=[{np.quantile(b2, .025):+.3f}, {np.quantile(b2, .975):+.3f}] "
          f"60s往返={c.rt.mean():+.4f}")

print("\n=== 对照组（|dmid60|<0.02）===")
cc = cool(base[base.dmid60.abs() < 0.02])
ci(cc.rt, "60s 往返净收益")
ci(cc.won.astype(float), "结算胜率")
print(f"  触发 ask 均值={cc.ask.mean():.3f}")

print("\n=== 事件口径/频率 ===")
print(f"  底池 {len(base):,} 行 / {base.market_slug.nunique()} 市场 / 3.42 天")
print(f"  暴跌事件 {len(e)} 个 → {len(e)/3.42:.1f} 次/天，覆盖 {e.market_slug.nunique()} 个市场")
print(f"  每个市场平均 {len(e)/max(e.market_slug.nunique(),1):.2f} 次")
