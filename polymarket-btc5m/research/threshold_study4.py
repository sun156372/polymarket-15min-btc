"""只读统计 v4：逐币种校准。BTC 与山寨币的 spread/深度量级差一个数量级，全局常数阈值会把 BTC 筛没。

只读，不落盘。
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
df["n_ask"] = df["ask_prices"].map(len)
df["ask_depth"] = df["ask_sizes"].map(lambda v: float(np.sum(v)))
df["bid_depth"] = df["bid_sizes"].map(lambda v: float(np.sum(v)))
df["spread"] = df["best_ask"] - df["best_bid"]
df["mid"] = (df["best_bid"] + df["best_ask"]) / 2
df = df.sort_values(["market_slug", "token_id", "captured_at"])

rows = []
for _, g in df.groupby(["market_slug", "token_id"], sort=False):
    g = g.reset_index(drop=True)
    idx = pd.DatetimeIndex(g["captured_at"])
    grid = pd.date_range(idx.min(), idx.max(), freq="1s", tz="UTC")

    def rs(col):
        return pd.Series(g[col].to_numpy(), index=idx).reindex(grid)

    mid, sp, ad = rs("mid"), rs("spread"), rs("ask_depth")
    lg = np.log(mid.clip(EPS, 1 - EPS) / (1 - mid.clip(EPS, 1 - EPS)))
    out = g[["market_slug", "coin", "outcome", "captured_at", "seconds_to_close", "spread", "mid",
             "ask_depth", "n_ask", "winner", "is_winning_outcome"]].copy()
    out["dlogit_5s"] = (lg - lg.shift(5)).reindex(idx).to_numpy()
    out["dmid_5s"] = (mid - mid.shift(5)).reindex(idx).to_numpy()
    out["mid_lag5"] = mid.shift(5).reindex(idx).to_numpy()
    out["base_spread"] = sp.rolling("300s", min_periods=30).median().reindex(idx).to_numpy()
    out["base_depth"] = ad.rolling("300s", min_periods=30).median().reindex(idx).to_numpy()
    out["n_obs_5s"] = mid.rolling("5s", min_periods=1).count().reindex(idx).to_numpy()
    rows.append(out)

f = pd.concat(rows, ignore_index=True)
w = f[(f.seconds_to_close >= 60) & (f.seconds_to_close <= 240)].copy()
w["depth_ratio"] = w.ask_depth / w.base_depth.replace(0, np.nan)
w["spread_ratio"] = w.spread / w.base_spread.replace(0, np.nan)

print(f"{'coin':>5} {'市场':>4} {'行数':>6} {'spread中位':>9} {'深度中位':>9} {'深度比p10':>8} {'|dmid|>=.1':>10} {'dlogit<=-1':>10}")
for coin, g in w.groupby("coin"):
    print(f"{coin:>5} {g.market_slug.nunique():>4} {len(g):>6,} {g.spread.median():>9.3f} "
          f"{g.ask_depth.median():>9,.0f} {g.depth_ratio.quantile(.10):>8.3f} "
          f"{(g.dmid_5s.abs()>=0.10).mean():>10.1%} {(g.dlogit_5s<=-1.0).mean():>10.1%}")

DAYS = (f.captured_at.max() - f.captured_at.min()).total_seconds() / 86400
print(f"\n样本跨度 {DAYS:.2f} 天")

# 逐币真空分位（作为校准表）
cal = w.groupby("coin").agg(
    depth_ratio_p05=("depth_ratio", lambda s: s.quantile(.05)),
    depth_ratio_p10=("depth_ratio", lambda s: s.quantile(.10)),
    spread_ratio_p90=("spread_ratio", lambda s: s.quantile(.90)),
    spread_ratio_p95=("spread_ratio", lambda s: s.quantile(.95)),
    spread_abs_p90=("spread", lambda s: s.quantile(.90)),
)
print("\n逐币校准表（真空阈值建议取值）:")
print(cal.round(3).to_string())


def run(name, depth_k, spread_k, dlogit_thr, dmid_thr):
    m = ((w.mid >= 0.05) & (w.mid <= 0.95) & (w.mid_lag5 >= 0.05) & (w.mid_lag5 <= 0.95)
         & (w.dlogit_5s <= -dlogit_thr) & (w.dmid_5s.abs() >= dmid_thr) & (w.n_obs_5s >= 2)
         & ((w.depth_ratio <= depth_k) | (w.spread_ratio >= spread_k)))
    c = w[m].sort_values(["market_slug", "outcome", "captured_at"]).copy()
    c["_gap"] = c.groupby(["market_slug", "outcome"])["captured_at"].diff().dt.total_seconds()
    ev = c[c._gap.isna() | (c._gap >= 60)]
    print(f"\n{name}  (depth_ratio<={depth_k} | spread_ratio>={spread_k}, dlogit<={-dlogit_thr}, |dmid|>={dmid_thr})")
    print(f"  行={len(c):>4} 市场={c.market_slug.nunique():>3} | 冷却后事件={len(ev):>4} 市场={ev.market_slug.nunique():>3}"
          f" | 折合 {len(ev)/DAYS:5.1f} 事件/天")
    per = ev.groupby("coin").size().sort_values(ascending=False)
    print(f"  逐币事件数: {per.to_dict()}")
    b = ev[ev.coin == "btc"]
    if len(b):
        print(f"  btc: {len(b)} 事件 / {b.market_slug.nunique()} 市场 | 结算获胜={b.is_winning_outcome.mean():.1%}"
              f" | spread中位={b.spread.median():.3f} depth_ratio中位={b.depth_ratio.median():.2f}")
    else:
        print("  btc: 0 事件")


run("相对口径·宽", 0.50, 3.0, 0.7, 0.08)
run("相对口径·默认", 0.30, 4.0, 1.0, 0.10)
run("相对口径·严", 0.15, 6.0, 1.5, 0.15)

rel = (w.dmid_5s.abs() / w.mid.replace(0, np.nan)).dropna()
print(f"\nSUMMARY window_rows={len(w)} window_markets={w.market_slug.nunique()} span_days={DAYS:.2f}")
print(f"SUMMARY btc_window_rows={len(w[w.coin == 'btc'])} rel_move_5s_p50={rel.median():.4f} rel_move_5s_p90={rel.quantile(.9):.4f}")
print("SUMMARY coin_calib " + " ".join(
    f"{c}:spread={g.spread.median():.3f},depth={g.ask_depth.median():.0f},dr_p10={g.depth_ratio.quantile(.1):.3f}"
    for c, g in w.groupby("coin")))
