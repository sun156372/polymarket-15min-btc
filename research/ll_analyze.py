"""跨市场领先-滞后：Binance BTC/USDT 1s vs Polymarket BTC 5m up-token mid。"""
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
OUT = DS / "cex"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------- CEX ----------------
cx = pd.read_parquet(OUT / "BTCUSDT_1s_all.parquet")
cx["sec"] = (cx["ts_ms"] // 1000).astype("int64")
cx = cx[["sec", "close", "volume", "trades"]].drop_duplicates("sec").set_index("sec").sort_index()
cx = cx.reindex(range(cx.index.min(), cx.index.max() + 1))
cx["close"] = cx["close"].ffill()
print(f"CEX 秒级 {len(cx):,} 行  缺口填充后 NaN={int(cx['close'].isna().sum())}")

# ---------------- Polymarket ----------------
pm = pd.read_parquet(DS / "cache" / "updown_5m.parquet")
pm = pm[(pm["coin"] == "btc") & (pm["contract_length"] == "5m")].copy() if "coin" in pm else pm.copy()
pm["mid"] = (pm["best_bid"].astype("float64") + pm["best_ask"].astype("float64")) / 2
bad = pm["crossed"].fillna(0).astype(bool) | (pm["best_bid"] >= pm["best_ask"])
pm.loc[bad, "mid"] = np.nan
pm["sec"] = pm["captured_at"].dt.tz_convert("UTC").dt.tz_localize(None).astype("datetime64[s]").astype("int64")
pm = pm.dropna(subset=["mid"])
pm = pm.groupby(["market_slug", "sec"], as_index=False)["mid"].mean()
print(f"PM 快照 {len(pm):,} 行 / {pm.market_slug.nunique()} 市场")

# 每个市场在自己的活跃期内补成 1 秒网格，最多前向填充 5 秒（PM 无更新的秒 = mid 不变）
parts = []
for slug, g in pm.groupby("market_slug"):
    g = g.set_index("sec")["mid"].sort_index()
    cut = g.index.max() + 1
    gi = g.reindex(range(g.index.min(), cut))
    keep = gi.notna().cummax()
    gi = gi.ffill(limit=5)[keep]
    parts.append(pd.DataFrame({"sec": gi.index, "mid": gi.to_numpy(), "market_slug": slug}))
pmg = pd.concat(parts, ignore_index=True)
print(f"PM 1s 网格 {len(pmg):,} 行")

df = pmg.merge(cx.reset_index().rename(columns={"index": "sec"}), on="sec", how="inner").sort_values("sec")
print(f"对齐后 {len(df):,} 行  覆盖 {df.sec.nunique():,} 秒")

# ---------------- 变化率 ----------------
c = df["close"].to_numpy(float)
m = df["mid"].to_numpy(float)
for h in (1, 5, 10, 30):
    df[f"r_cex_{h}"] = np.r_[np.full(h, np.nan), np.log(c[h:] / c[:-h])] if h < len(c) else np.nan
    df[f"d_pm_{h}"] = np.r_[np.full(h, np.nan), m[h:] - m[:-h]]


def lag_corr(xcol: str, ycol: str, max_lag: int = 15) -> pd.DataFrame:
    x = df[xcol].to_numpy(float)
    y = df[ycol].to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(y)
    rows = []
    for k in range(-max_lag, max_lag + 1):
        # corr(x[t], y[t+k])：k>0 表示 PM 滞后 k 秒
        a = x[max(0, -k): len(x) - max(0, k)]
        b = y[max(0, k): len(y) - max(0, -k)]
        msk = np.isfinite(a) & np.isfinite(b)
        if msk.sum() < 100:
            continue
        aa, bb = a[msk], b[msk]
        if aa.std() == 0 or bb.std() == 0:
            continue
        rows.append({"lag_s": k, "corr": float(np.corrcoef(aa, bb)[0, 1]), "n": int(msk.sum())})
    return pd.DataFrame(rows)


print("\n" + "=" * 96)
print("同期相关性（k=0 即同一秒）")
print("=" * 96)
for h in (1, 5, 10, 30):
    sub = df.dropna(subset=[f"r_cex_{h}", f"d_pm_{h}"])
    if len(sub) < 100:
        continue
    r = np.corrcoef(sub[f"r_cex_{h}"], sub[f"d_pm_{h}"])[0, 1]
    print(f"  {h:>2}s 变化: n={len(sub):>7,}  corr={r:+.4f}")

print("\n" + "=" * 96)
print("领先-滞后（k>0 = PM 滞后 CEX k 秒）")
print("=" * 96)
curves = {}
for h in (1, 5):
    lc = lag_corr(f"r_cex_{h}", f"d_pm_{h}", 15)
    curves[h] = lc
    best = lc.loc[lc["corr"].abs().idxmax()]
    print(f"\n--- {h}s 变化 ---")
    line = "  ".join(f"{int(r.lag_s):+d}:{r.corr:+.3f}" for r in lc.itertuples())
    print("  " + line)
    print(f"  峰值 lag={int(best['lag_s'])}s corr={best['corr']:+.4f} (n={int(best['n']):,})")
    lc.to_csv(OUT / f"lagcorr_{h}s.csv", index=False)

# ---------------- 事件研究：CEX 急拉/急跌后 PM 的追赶 ----------------
print("\n" + "=" * 96)
print("事件研究：CEX 5 秒大幅波动后，PM mid 在 t+0..t+10 秒的累计变化（概率点）")
print("=" * 96)
ev_rows = []
hor = 10
for q in (0.99, 0.995, 0.999):
    thr = df["r_cex_5"].abs().quantile(q)
    print(f"\n阈值 |r_cex_5s| >= {thr*100:.3f}%  (分位 {q:.1%})")
    for sign, name in ((1, "急涨"), (-1, "急跌")):
        mask = (df["r_cex_5"] * sign) >= thr
        idx = np.flatnonzero(mask.to_numpy())
        idx = idx[(idx + hor) < len(df)]
        print(f"  {name}: n={len(idx):,}")
        for k in range(0, hor + 1):
            # 事件后 k 秒相对事件时刻的 PM mid 变化
            j = idx + k
            dm = m[j] - m[idx]
            dm = dm[np.isfinite(dm)]
            ev_rows.append({"q": q, "side": name, "k": k, "mean_dmid": float(np.mean(dm)),
                            "median_dmid": float(np.median(dm)), "n": len(dm),
                            "pct_moved": float(np.mean(dm != 0))})
        sel = [r for r in ev_rows if r["q"] == q and r["side"] == name]
        print("    " + "  ".join(f"+{r['k']}s:{r['median_dmid']:+.4f}" for r in sel))

pd.DataFrame(ev_rows).to_csv(OUT / "event_response.csv", index=False)
df[["sec", "market_slug", "close", "mid", "r_cex_5", "d_pm_5"]].to_parquet(OUT / "aligned.parquet", index=False)
print("\n保存 →", OUT)
