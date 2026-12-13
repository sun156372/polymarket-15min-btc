"""只读统计 v2：用 logit 变化 + 绝对点位 + 市场自身深度基线，给出一套可用的初版阈值。

只读，不落盘，不涉及入场/出场逻辑。目的：证明"初版定义"在这份数据上能筛出
量级合理（几百条）的候选窗口，而不是筛出 30% 的行或 0 行。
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

EPS = 1e-6
p = sorted((ROOT / "data_source_probe").rglob("updown_5m.parquet"))[0]
df = pd.read_parquet(p)
df["n_bid"] = df["bid_prices"].map(len)
df["n_ask"] = df["ask_prices"].map(len)
df["bid_depth"] = df["bid_sizes"].map(lambda v: float(np.sum(v)))
df["ask_depth"] = df["ask_sizes"].map(lambda v: float(np.sum(v)))
df["spread"] = df["best_ask"] - df["best_bid"]
df["mid"] = (df["best_bid"] + df["best_ask"]) / 2
df["imbalance"] = (df["bid_depth"] - df["ask_depth"]) / (df["bid_depth"] + df["ask_depth"])
df = df.sort_values(["market_slug", "token_id", "captured_at"])

frames = []
for _, g in df.groupby(["market_slug", "token_id"], sort=False):
    g = g.reset_index(drop=True)
    idx = pd.DatetimeIndex(g["captured_at"])
    grid = pd.date_range(idx.min(), idx.max(), freq="1s", tz="UTC")
    mid = pd.Series(g["mid"].to_numpy(), index=idx).reindex(grid)
    ad = pd.Series(g["ask_depth"].to_numpy(), index=idx).reindex(grid)
    bd = pd.Series(g["bid_depth"].to_numpy(), index=idx).reindex(grid)
    sp = pd.Series(g["spread"].to_numpy(), index=idx).reindex(grid)
    logit = np.log(mid.clip(EPS, 1 - EPS) / (1 - mid.clip(EPS, 1 - EPS)))
    out = g.copy()
    for lag in (1, 5, 10):
        out[f"dlogit_{lag}s"] = (logit - logit.shift(lag)).reindex(idx).to_numpy()
        out[f"dmid_{lag}s"] = (mid - mid.shift(lag)).reindex(idx).to_numpy()
        out[f"ask_depth_ret_{lag}s"] = (ad / ad.shift(lag) - 1).reindex(idx).to_numpy()
        out[f"bid_depth_ret_{lag}s"] = (bd / bd.shift(lag) - 1).reindex(idx).to_numpy()
        out[f"dspread_{lag}s"] = (sp - sp.shift(lag)).reindex(idx).to_numpy()
    out["dt_5s"] = 5.0
    out["has_5s"] = mid.shift(5).reindex(idx).notna().to_numpy()
    frames.append(out)

d = pd.concat(frames, ignore_index=True)

# 市场自身深度基线（该市场生命周期内两侧齐备时 ask_depth 的中位数）
base = (d[(d.n_bid > 0) & (d.n_ask > 0)]
        .groupby("market_slug")["ask_depth"].median().rename("ask_depth_base"))
d = d.merge(base, left_on="market_slug", right_index=True, how="left")
d["ask_depth_ratio"] = d["ask_depth"] / d["ask_depth_base"].replace(0, np.nan)

both = d[(d.n_bid > 0) & (d.n_ask > 0) & d.spread.notna() & (d.spread >= 0)]
print(f"两侧齐备行: {len(both):,} / {len(d):,} ({len(both)/len(d):.1%})")
print("spread(两侧齐备) 分位: " + "  ".join(
    f"p{int(q*100)}={both.spread.quantile(q):.3f}" for q in (.5, .75, .9, .95, .99)))
print("ask_depth 分位: " + "  ".join(
    f"p{int(q*100)}={both.ask_depth.quantile(q):,.0f}" for q in (.01, .05, .10, .25, .5)))

mid_ok = both[(both.mid >= 0.05) & (both.mid <= 0.95)]
print(f"\nmid∈[0.05,0.95] 行: {len(mid_ok):,} ({len(mid_ok)/len(both):.1%})")
for lag in (1, 5, 10):
    s = mid_ok[f"dlogit_{lag}s"].abs().dropna()
    a = mid_ok[f"dmid_{lag}s"].abs().dropna()
    print(f"|dlogit_{lag}s| p50={s.median():.2f} p75={s.quantile(.75):.2f} p90={s.quantile(.9):.2f} p99={s.quantile(.99):.2f}"
          f" | |dmid_{lag}s| p50={a.median():.3f} p75={a.quantile(.75):.3f} p90={a.quantile(.9):.3f} p99={a.quantile(.99):.3f}")

print("\n深度比 ask_depth/该市场中位深度 分位: " + "  ".join(
    f"p{int(q*100)}={both.ask_depth_ratio.quantile(q):.3f}" for q in (.01, .05, .10, .25, .5, .75)))

win = mid_ok[(mid_ok.seconds_to_close >= 60) & (mid_ok.seconds_to_close <= 240) & mid_ok.has_5s]
print(f"\n窗口 60<=stc<=240 且 has_5s: {len(win):,} 行 / {win.market_slug.nunique()} 市场")

def count(vac, ext, label):
    m = vac & ext & (win.seconds_to_close >= 60) & (win.seconds_to_close <= 240) & win.has_5s
    sub = win[m]
    if len(sub) == 0:
        print(f"  {label:<62} 0")
        return
    # 去重：同市场 30s 内只算一次事件
    ev = (sub.sort_values("captured_at").groupby("market_slug")
          .apply(lambda g: (g.captured_at.diff().dt.total_seconds().fillna(999) > 30).cumsum(), include_groups=False))
    n_ev = int(ev.nunique()) if hasattr(ev, "nunique") else len(sub)
    ev_cnt = int(sum(1 for g in sub.sort_values("captured_at").groupby("market_slug")
                     for _ in [1] if False)) or 0
    print(f"  {label:<62} 行={len(sub):>5} 市场={sub.market_slug.nunique():>3} 胜率={sub.is_winning_outcome.mean():5.1%}")

print("\n候选量网格（窗口 60-240s，mid∈[0.05,0.95]，要求 t-5s 存在）:")
for ext_name, ext in [
    ("|dlogit_5s|>=0.7 (≈2.0x)", win.dlogit_5s.abs() >= 0.7),
    ("|dlogit_5s|>=1.0 (≈2.7x)", win.dlogit_5s.abs() >= 1.0),
    ("|dlogit_5s|>=1.5 (≈4.5x)", win.dlogit_5s.abs() >= 1.5),
    ("|dmid_5s|>=0.10", win.dmid_5s.abs() >= 0.10),
    ("|dmid_5s|>=0.15", win.dmid_5s.abs() >= 0.15),
]:
    for vac_name, vac in [
        ("spread>=0.06", win.spread >= 0.06),
        ("spread>=0.10", win.spread >= 0.10),
        ("depth_ratio<=0.30", win.ask_depth_ratio <= 0.30),
        ("depth_ratio<=0.15 & n_ask<=3", (win.ask_depth_ratio <= 0.15) & (win.n_ask <= 3)),
        ("spread>=0.06 | depth_ratio<=0.15", (win.spread >= 0.06) | (win.ask_depth_ratio <= 0.15)),
    ]:
        count(vac, ext, f"{ext_name:<26} + {vac_name}")

print("\n单边真空的到期聚类（ask_depth_ratio<=0.15 按 seconds_to_close 分桶）:")
b = win.copy()
b["bucket"] = pd.cut(b.seconds_to_close, [-1, 30, 60, 120, 180, 240, 301],
                     labels=["0-30", "31-60", "61-120", "121-180", "181-240", "241+"])
tot = b.groupby("bucket", observed=True).size()
hit = b[b.ask_depth_ratio <= 0.15].groupby("bucket", observed=True).size().reindex(tot.index).fillna(0)
for k in tot.index:
    print(f"  stc {str(k):>8}: 行={int(tot[k]):>5}  真空占 {hit[k]/max(tot[k],1):6.2%}")
