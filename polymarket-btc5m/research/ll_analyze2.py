"""修正版：只用 Up token，做领先-滞后；同时诊断 A2 成交表可否用于扩样。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data_probe" / ".pylibs"))
try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
except Exception:  # noqa: BLE001
    pass

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DS = ROOT / "data_source_probe"
cx = pd.read_parquet(DS / "cex" / "BTCUSDT_1s_all.parquet")
cx["sec"] = (cx["ts_ms"] // 1000).astype("int64")
cx = cx[["sec", "close"]].drop_duplicates("sec").set_index("sec").sort_index()
cx = cx.reindex(range(cx.index.min(), cx.index.max() + 1))
cx["close"] = cx["close"].ffill()

pm = pd.read_parquet(DS / "cache" / "updown_5m.parquet")
pm = pm[(pm["coin"] == "btc") & (pm["contract_length"] == "5m") & (pm["outcome"] == "Up")].copy()
pm["mid"] = (pm["best_bid"].astype("float64") + pm["best_ask"].astype("float64")) / 2
bad = pm["crossed"].fillna(0).astype(bool) | (pm["best_bid"] >= pm["best_ask"])
pm.loc[bad, "mid"] = np.nan
pm["sec"] = pm["captured_at"].dt.tz_convert("UTC").dt.tz_localize(None).astype("datetime64[s]").astype("int64")
pm = pm.dropna(subset=["mid"])
print(f"Up token 快照 {len(pm):,} 行 / {pm.market_slug.nunique()} 市场")

parts = []
for slug, g in pm.groupby("market_slug"):
    s = g.set_index("sec")["mid"].groupby(level=0).mean().sort_index()
    gi = s.reindex(range(s.index.min(), s.index.max() + 1))
    keep = gi.notna().cummax()
    gi = gi.ffill(limit=5)[keep]
    parts.append(pd.DataFrame({"sec": gi.index, "mid": gi.to_numpy(), "market_slug": slug}))
pmg = pd.concat(parts, ignore_index=True)
df = pmg.merge(cx.reset_index().rename(columns={"index": "sec"}), on="sec", how="inner").sort_values("sec")
print(f"对齐后 {len(df):,} 行 / {df.sec.nunique():,} 秒 / {df.market_slug.nunique()} 市场\n")

c = df["close"].to_numpy(float)
m = df["mid"].to_numpy(float)
for h in (1, 5, 10, 30):
    df[f"r_cex_{h}"] = np.r_[np.full(h, np.nan), np.log(c[h:] / c[:-h])]
    df[f"d_pm_{h}"] = np.r_[np.full(h, np.nan), m[h:] - m[:-h]]

print("=" * 90)
print("同期相关（Up token mid 变化 vs CEX 收益）")
print("=" * 90)
for h in (1, 5, 10, 30):
    sub = df.dropna(subset=[f"r_cex_{h}", f"d_pm_{h}"])
    r = float(np.corrcoef(sub[f"r_cex_{h}"], sub[f"d_pm_{h}"])[0, 1])
    nz = (sub[f"d_pm_{h}"] != 0).mean()
    print(f"  {h:>2}s: n={len(sub):>6,} corr={r:+.4f}  PM 有变化的秒占比={nz:.1%}")

print("\n" + "=" * 90)
print("领先-滞后曲线（k>0 表示 PM 滞后 CEX k 秒）")
print("=" * 90)
rows = []
for h in (5, 10):
    x = df[f"r_cex_{h}"].to_numpy(float)
    y = df[f"d_pm_{h}"].to_numpy(float)
    for k in range(-20, 21):
        a = x[max(0, -k): len(x) - max(0, k)] if k else x
        b = y[max(0, k): len(y) - max(0, -k)] if k else y
        msk = np.isfinite(a) & np.isfinite(b)
        if int(msk.sum()) < 200:
            continue
        aa, bb = a[msk], b[msk]
        if aa.std() == 0 or bb.std() == 0:
            continue
        rows.append({"h": h, "lag_s": k, "corr": float(np.corrcoef(aa, bb)[0, 1]), "n": int(msk.sum())})
lc = pd.DataFrame(rows)
lc.to_csv(DS / "cex" / "lagcorr_up.csv", index=False)
for h in (5, 10):
    s = lc[lc["h"] == h].sort_values("lag_s")
    print(f"\n--- {h}s ---")
    print("  " + "  ".join(f"{int(a):+d}:{b:+.3f}" for a, b in zip(s["lag_s"], s["corr"])))
    i = s["corr"].abs().idxmax()
    print(f"  最强 |corr|: lag={int(s.loc[i, 'lag_s']):+d}s corr={s.loc[i, 'corr']:+.4f}")
    pos = s[s["lag_s"] >= 0].sort_values("corr", ascending=False).head(3)
    print("  正滞后 Top3: " + ", ".join(f"lag{int(a):+d} {b:+.4f}" for a, b in zip(pos["lag_s"], pos["corr"])))

print("\n" + "=" * 90)
print("事件研究（Up token，均值累计变化，单位：概率点）")
print("=" * 90)
hor = 10
ev = []
for q in (0.98, 0.99, 0.995):
    thr = float(np.nanquantile(np.abs(df["r_cex_5"].to_numpy(float)), q))
    for sign, name in ((1, "急涨"), (-1, "急跌")):
        mask = (df["r_cex_5"] * sign) >= thr
        idx = np.flatnonzero(mask.to_numpy())
        idx = idx[(idx + hor) < len(df)]
        curve = []
        for k in range(0, hor + 1):
            j = idx + k
            dm = m[j] - m[idx]
            dm = dm[np.isfinite(dm)]
            curve.append(float(np.mean(dm)) if len(dm) else float("nan"))
            ev.append({"q": q, "side": name, "k": k, "mean": curve[-1], "n": len(dm)})
        print(f"  |r5|>={thr * 100:.3f}% {name} n={len(idx):>4}: "
              + "  ".join(f"+{i}:{v:+.4f}" for i, v in enumerate(curve)))
pd.DataFrame(ev).to_csv(DS / "cex" / "event_up.csv", index=False)

print("\n" + "=" * 90)
print("A2 扩样可行性诊断")
print("=" * 90)
tr = pd.read_parquet(DS / "a2" / "trades" / "2026-03-04.parquet")
print("trades cols:", list(tr.columns))
print(tr.head(3).to_string(index=False))
mk = pd.read_parquet(DS / "a2" / "markets_all.parquet")
print("\nmarkets_all cols:", list(mk.columns))
print(mk.head(2).to_string(index=False))
