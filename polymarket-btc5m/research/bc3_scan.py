"""更保守的 Maker 成交假设：必须真的吃到「够量」才成交（size-aware），测 EV 是否还站得住。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data_source_probe"))
sys.path.insert(0, str(ROOT / "data_probe" / ".pylibs"))
try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
except Exception:  # noqa: BLE001
    pass

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import ml_dataset as MD  # noqa: E402
import tb_core  # noqa: E402

TICK = 0.01
A2 = ROOT / "data_source_probe" / "a2"
OUT = ROOT / "data_source_probe" / "ml"

SER = []
for p in sorted((A2 / "trades").glob("*.parquet")):
    d = pd.read_parquet(p)
    d = d[(d.asset.astype(str).str.upper() == "BTC") & d.market_id.str.contains("-updown-5m-", na=False)]
    if d.empty:
        continue
    d["start_ms"] = d.market_id.str.rsplit("-", n=1).str[-1].astype("int64") * 1000
    d["ts_ms"] = d.timestamp.astype("datetime64[ms]").astype("int64")
    d = d.sort_values(["market_id", "token_id", "ts_ms"])
    for (mk, tk), g in d.groupby(["market_id", "token_id"], sort=False):
        g = g.reset_index(drop=True)
        t = (g.ts_ms - g.ts_ms.iloc[0]).to_numpy(float) / 1000.0
        px = g.price.to_numpy(float)
        sz = g["size"].to_numpy(float)
        stc = (g.start_ms.iloc[0] + 300_000 - g.ts_ms.to_numpy(float)) / 1000.0
        ts_abs = g.ts_ms.to_numpy(float) / 1000.0
        keep = (stc >= -5) & (stc <= 320)
        if keep.sum() < 20:
            continue
        t, px, sz, stc, ts_abs = t[keep], px[keep], sz[keep], stc[keep], ts_abs[keep]
        won = bool(px[-1] > 0.5) if abs(px[-1] - 0.5) > 0.25 else None
        if won is None and abs(px[int(np.argmin(np.abs(stc)))] - 0.5) > 0.25:
            won = bool(px[int(np.argmin(np.abs(stc)))] > 0.5)
        if won is None:
            continue
        SER.append(dict(market=str(mk), t=t, px=px, sz=sz, stc=stc, ts=ts_abs, won=won))

TR = []
for s in SER:
    for i, _ in MD.find_triggers(s["t"], s["px"], s["stc"]):
        TR.append(dict(s=s, i=i, ts=float(s["ts"][i])))
TR.sort(key=lambda r: r["ts"])
print(f"序列 {len(SER):,} | 触发 {len(TR):,}")


def trade_sizeaware(px, sz, i, won, R, m, Q, horizon=60.0, t=None):
    """挂 L=px[i]-tick 买 Q 股；只有在 horizon 秒内被砸到「累计成交量≥Q」才成交。"""
    n = len(px)
    L = px[i] - TICK
    if not (0.0 < L < 1.0):
        return "MISS", np.nan, np.nan
    cum, j0 = 0.0, -1
    for k in range(i + 1, n):
        if t[k] - t[i] > horizon:
            break
        if px[k] <= L:
            cum += sz[k]
            if cum >= Q:
                j0 = k
                break
    if j0 < 0:
        return "MISS", np.nan, np.nan
    e = L
    TP, SL = min(e + m * R, 0.99), max(e - R, 0.01)
    for k in range(j0, n):
        if px[k] <= SL:
            return "SL", float(px[k]) - e - tb_core.fee(px[k]), cum
        if px[k] >= TP:
            return "TP", TP - e, cum
    return "SETTLE", (1.0 if won else 0.0) - e, cum


print("\n" + "=" * 112)
print("Size-aware Maker：必须累计吃到 Q 股才算成交（对比「任意一笔打到就成交」的乐观口径）")
print("=" * 112)
rows = []
for R, m, Q in ((0.05, 1.0, 20), (0.05, 1.0, 50), (0.05, 1.0, 100), (0.10, 1.0, 50),
                (0.05, 0.5, 50), (0.05, 1.0, 200)):
    out = [trade_sizeaware(r["s"]["px"], r["s"]["sz"], r["i"], r["s"]["won"], R, m, Q, t=r["s"]["t"]) for r in TR]
    reason = np.array([o[0] for o in out])
    net = np.array([o[1] for o in out], float)
    filled = reason != "MISS"
    if filled.sum() < 30:
        print(f"m={m}:1 R={R} Q={Q}: 成交样本仅 {int(filled.sum())}，跳过")
        continue
    hit = (reason[filled] == "TP").mean()
    ev = np.nanmean(net[filled])
    se = np.nanstd(net[filled], ddof=1) / np.sqrt(filled.sum())
    be = 1.0 / (1.0 + m)
    print(f"m={m:.2f}:1 R={R:.2f} Q={Q:>4} | 成交率 {filled.mean():>6.1%} n={int(filled.sum()):<4} "
          f"命中 {hit:>6.1%} (平衡 {be:.1%}) 净EV {ev:>+7.4f}±{1.96*se:.4f} "
          f"{'✅' if ev > 0 else ''}")
    rows.append(dict(R=R, m=m, Q=Q, fill=float(filled.mean()), n=int(filled.sum()), hit=float(hit),
                     be=be, ev=float(ev), ci=float(1.96 * se)))
pd.DataFrame(rows).to_csv(OUT / "maker_sizeaware_a2.csv", index=False)
print(f"\n保存 → {OUT / 'maker_sizeaware_a2.csv'}")
