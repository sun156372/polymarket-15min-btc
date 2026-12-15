"""如果按「CEX 急涨 → 立刻吃 Up token 的 ask，k 秒后按 bid 卖出」执行，扣费后 EV 是多少。"""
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
FEE = 0.07

cx = pd.read_parquet(DS / "cex" / "BTCUSDT_1s_all.parquet")
cx["sec"] = (cx["ts_ms"] // 1000).astype("int64")
cx = cx[["sec", "close"]].drop_duplicates("sec").set_index("sec").sort_index()
cx = cx.reindex(range(cx.index.min(), cx.index.max() + 1))
cx["close"] = cx["close"].ffill()

pm = pd.read_parquet(DS / "cache" / "updown_5m.parquet")
pm = pm[(pm["coin"] == "btc") & (pm["contract_length"] == "5m") & (pm["outcome"] == "Up")].copy()
pm["bid"] = pm["best_bid"].astype("float64")
pm["ask"] = pm["best_ask"].astype("float64")
bad = pm["crossed"].fillna(0).astype(bool) | (pm["bid"] >= pm["ask"])
pm.loc[bad, ["bid", "ask"]] = np.nan
pm["sec"] = pm["captured_at"].dt.tz_convert("UTC").dt.tz_localize(None).astype("datetime64[s]").astype("int64")

parts = []
for slug, g in pm.groupby("market_slug"):
    g = g.set_index("sec")[["bid", "ask"]].groupby(level=0).mean().sort_index()
    gi = g.reindex(range(g.index.min(), g.index.max() + 1))
    keep = gi["bid"].notna().cummax()
    gi = gi.ffill(limit=5)[keep]
    gi["market_slug"] = slug
    parts.append(gi.reset_index())
pmg = pd.concat(parts, ignore_index=True)

df = pmg.merge(cx.reset_index().rename(columns={"index": "sec"}), on="sec", how="inner").sort_values("sec")
c = df["close"].to_numpy(float)
bid = df["bid"].to_numpy(float)
ask = df["ask"].to_numpy(float)
df["r_cex_5"] = np.r_[np.full(5, np.nan), np.log(c[5:] / c[:-5])]
print(f"对齐 {len(df):,} 行 / {df.sec.nunique():,} 秒；bid/ask 有效率 {np.isfinite(bid).mean():.1%}")

rows = []
for q in (0.02, 0.01, 0.005):
    thr = float(np.nanquantile(np.abs(df['r_cex_5'].to_numpy(float)), 1 - q))
    for sign, name in ((1, "急涨"), (-1, "急跌")):
        idx = np.flatnonzero(((df["r_cex_5"] * sign) >= thr).to_numpy())
        for k in range(1, 11):
            j = idx + k
            j = j[(j < len(df)) & np.isfinite(ask[idx[: len(j)]])]
            if len(j) < 20:
                continue
            i = j - k
            a = ask[i]
            b = bid[j]
            ok = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0) & (a < 0.99) & (b > 0.01)
            if ok.sum() < 20:
                continue
            a, b = a[ok], b[ok]
            fee = FEE * a * (1 - a) + FEE * b * (1 - b)
            ev = b - a - fee
            rows.append({"quantile": q, "side": name, "hold_s": k, "n": int(ok.sum()),
                         "entry_ask": float(a.mean()), "exit_bid": float(b.mean()),
                         "gross": float((b - a).mean()), "fee": float(fee.mean()),
                         "ev": float(ev.mean()), "win": float((ev > 0).mean()),
                         "se": float(ev.std(ddof=1) / np.sqrt(len(ev)))})
res = pd.DataFrame(rows)
res.to_csv(DS / "cex" / "lag_trade_ev.csv", index=False)

print("\n" + "=" * 104)
print("跨市场时差交易：CEX 5s 急动 → 吃 Up token ask → 持有 k 秒按 bid 卖出（含双边 taker 费）")
print("=" * 104)
for q in (0.02, 0.01, 0.005):
    sub = res[res["quantile"] == q]
    if sub.empty:
        continue
    print(f"\n--- 阈值分位 {q:.1%}（|r_cex_5s| >= {float(np.nanquantile(np.abs(df['r_cex_5'].to_numpy(float)), 1-q))*100:.3f}%）---")
    for side in ("急涨", "急跌"):
        s = sub[sub["side"] == side].sort_values("hold_s")
        if s.empty:
            continue
        best = s.loc[s["ev"].idxmax()]
        print(f"  {side}: n={int(s['n'].iloc[0])}  最优持有 {int(best['hold_s'])}s → "
              f"gross {best['gross']:+.4f}  费 {best['fee']:.4f}  EV {best['ev']:+.4f} ±{1.96*best['se']:.4f}  "
              f"胜率 {best['win']:.1%}")
        print("     " + "  ".join(f"{int(r.hold_s)}s:{r.ev:+.4f}" for r in s.itertuples()))
print("\n保存 →", DS / "cex" / "lag_trade_ev.csv")
