"""修正参考价的对齐口径后重跑：1 分钟 K 线以「bar 开始的秒」打标，close 属于该分钟末尾，
若直接 ffill 到秒，则第 i 秒用到的是最多 60 秒之后的价格 = 前视偏差。这里把 close 索引 +60s 后再对齐。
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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DS = ROOT / "data_source_probe"
FEE = 0.07
PAD = 0.005
DAYS = [f"2026-03-{d:02d}" for d in range(6, 20)]

cps = []
for d in DAYS:
    f = DS / "a2" / "ref" / f"crypto_prices_{d}.parquet"
    if f.exists():
        c = pd.read_parquet(f)
        cps.append(c[c["asset"] == "BTC"])
cp = pd.concat(cps, ignore_index=True)
cp["ts"] = pd.to_datetime(cp["timestamp"], utc=True)
cp = cp.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
cp["sec"] = cp["ts"].dt.tz_convert("UTC").dt.tz_localize(None).astype("datetime64[s]").astype("int64")
print("=" * 100)
print("0) 验证 K 线打标口径")
print("=" * 100)
gaps = cp["sec"].diff().value_counts().to_dict()
print("  相邻 bar 的秒差分布:", dict(list(gaps.items())[:5]))
match = (cp["close"].shift(1) - cp["open"]).abs()
print(f"  |上一根 close − 本根 open| 中位 = {match.median():.2f} 美元；"
      f"|本根 close − 本根 open| 中位 = {(cp['close']-cp['open']).abs().median():.2f} 美元")
print("  → 差值接近 0 说明 bar 首尾相接、以开始秒打标，close 属于该分钟末尾 ⇒ 必须 +60s 后再用于秒级对齐")

cp = cp.set_index("sec")[["close", "low", "high"]]
cp.index = cp.index + 60                      # close 在 bar 结束时才可知
full = pd.DataFrame(index=range(int(cp.index.min()), int(cp.index.max()) + 61))
cp = full.join(cp).ffill()
close_s = cp["close"].to_numpy()
low_s = cp["low"].to_numpy()
idx0 = int(cp.index[0])
print(f"  因果化后参考价覆盖 {len(cp):,} 秒")

mk = pd.read_parquet(DS / "a2" / "markets_all.parquet")
mk = mk[(mk["market_type"] == "crypto_5m") & (mk["asset"] == "BTC")].copy()
mk["start_s"] = mk["market_id"].str.rsplit("-", n=1).str[-1].astype("int64")
mk["end_s"] = mk["start_s"] + 300
res = pd.read_parquet(DS / "a2" / "resolutions_all.parquet")[["condition_id", "outcome"]]
mk = mk.merge(res, on="condition_id", how="left")
mk = mk[mk["outcome"].isin(["Up", "Down"])]
tok2mk = mk.set_index("market_id")

tr = pd.concat([pd.read_parquet(DS / "a2" / "trades_1s" / f"{d}.parquet") for d in DAYS], ignore_index=True)
tr = tr.merge(tok2mk[["outcome"]], left_on="market_id", right_index=True, how="inner")
last = tr.sort_values("sec").groupby(["market_id", "token_id"], as_index=False).tail(1)
win_tok = last.loc[last.groupby("market_id")["price"].idxmax()].set_index("market_id")["token_id"]
tr["is_up"] = (tr["token_id"] == tr["market_id"].map(win_tok)) == (tr["outcome"] == "Up")
up = tr[tr["is_up"]]

rows = []
for mid, g in up.groupby("market_id", sort=False):
    m = tok2mk.loc[mid]
    if isinstance(m, pd.DataFrame):
        m = m.iloc[0]
    start, end = int(m["start_s"]), int(m["end_s"])
    grid = np.arange(start, end + 1)
    s = g.set_index("sec")["price"].sort_index()
    s = s[~s.index.duplicated()]
    p = s.reindex(grid).ffill(limit=20).to_numpy(float)
    if not np.isfinite(p).any():
        continue
    ref = cp.reindex(grid).ffill(limit=300)
    cl, lo = ref["close"].to_numpy(float), ref["low"].to_numpy(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        r60 = cl / np.roll(cl, 60) - 1.0
        spike = lo / np.roll(cl, 60) - 1.0
    r60[:60] = np.nan
    spike[:60] = np.nan
    rows.append(pd.DataFrame({
        "market_id": mid, "sec": grid, "stc": end - grid, "sec_from_open": grid - start,
        "price": p, "r60": r60, "spike": spike, "won": bool(m["outcome"] == "Up")}))
panel = pd.concat(rows, ignore_index=True)
panel = panel[np.isfinite(panel["price"])].sort_values(["market_id", "sec"])
print(f"  面板 {len(panel):,} 行 / {panel.market_id.nunique():,} 市场")
panel.to_parquet(DS / "a2" / "ref_panel_causal.parquet", index=False)

panel["dp60"] = panel.groupby("market_id")["price"].diff(60)
first2 = panel[(panel["sec_from_open"] >= 60) & (panel["sec_from_open"] <= 120)].dropna(subset=["dp60", "r60"])
print("\n" + "=" * 100)
print("1) 同频错配（因果对齐后）")
print("=" * 100)
print(f"  n={len(first2):,} 秒 | {first2.market_id.nunique():,} 市场 | corr={np.corrcoef(first2['r60'], first2['dp60'])[0,1]:+.4f}")
for lo, hi in ((-9, -0.003), (-0.003, -0.002), (-0.002, -0.001), (-0.001, -0.0005), (-0.0005, 0.0005), (0.0005, 9)):
    q = first2[(first2["r60"] > lo) & (first2["r60"] <= hi)]
    if len(q) < 100:
        continue
    print(f"  参考价 {lo*100:+.2f}%~{hi*100:+.2f}%: n={len(q):>7,} 赔率变化中位={q['dp60'].median():+.4f} "
          f"P10={q['dp60'].quantile(.1):+.4f} P90={q['dp60'].quantile(.9):+.4f}")


def simulate(p, stc, i0, R, m, pad=PAD):
    entry = p[i0] + pad
    if not (0.02 < entry < 0.97):
        return None
    tp, sl = entry + m * R, entry - R
    n, j = len(p), len(p) - 1
    for k in range(i0 + 1, n):
        if stc[k] <= 60:
            j = k
            break
        px = p[k]
        if not np.isfinite(px):
            continue
        if px >= tp:
            return tp - entry - FEE * entry * (1 - entry), "TP"
        if px <= sl:
            return sl - entry - FEE * entry * (1 - entry), "SL"
    px = p[j] if np.isfinite(p[j]) else entry
    return px - entry - FEE * entry * (1 - entry), "TIME"


print("\n" + "=" * 100)
print("2) 三重障碍（前 2 分钟触发，Ask=成交价+0.005，stc≤60 离场）")
print("=" * 100)
XS, PMAX, RS, MS = [0.05, 0.10, 0.15, 0.20, 0.30], [0.25, 0.30, 0.40, 0.50], [0.05, 0.10], [1.0, 1.5]
recs = []
for mid, g in panel.groupby("market_id", sort=False):
    p_up = g["price"].to_numpy(float)
    p_dn = 1.0 - p_up
    stc = g["stc"].to_numpy()
    r60 = g["r60"].to_numpy(float)
    sfo = g["sec_from_open"].to_numpy()
    for i in np.flatnonzero((sfo >= 60) & (sfo <= 120) & np.isfinite(r60) & np.isfinite(p_up)):
        drop = -r60[i] * 100
        for X in XS:
            if drop < X:
                continue
            for side, pp in (("跌下来的一侧", p_up), ("涨上去的一侧", p_dn)):
                for PM in PMAX:
                    if pp[i] > PM:
                        continue
                    for R in RS:
                        for m in MS:
                            out = simulate(pp, stc, i, R, m)
                            if out is not None:
                                recs.append((X, side, PM, R, m, out[0], out[1]))
gr = pd.DataFrame(recs, columns=["X", "side", "Pmax", "R", "m", "ev", "exit"])
gr.to_parquet(DS / "a2" / "ref_tb_trades_causal.parquet", index=False)
summ = (gr.groupby(["X", "side", "Pmax", "R", "m"])
          .agg(n=("ev", "size"), ev=("ev", "mean"), sd=("ev", "std"),
               win=("ev", lambda s: (s > 0).mean()), tp=("exit", lambda s: (s == "TP").mean()))
          .reset_index())
summ["se"] = summ["sd"] / np.sqrt(summ["n"])
summ = summ[summ["n"] >= 100]
summ.to_csv(DS / "a2" / "ref_tb_summary_causal.csv", index=False)
print(f"逐笔 {len(gr):,} 条")
for X in XS:
    for side in ("跌下来的一侧", "涨上去的一侧"):
        s = summ[(np.isclose(summ["X"], X)) & (summ["side"] == side)
                 & (np.isclose(summ["m"], 1.5)) & (np.isclose(summ["R"], 0.05))]
        if s.empty:
            continue
        b = s.loc[s["ev"].idxmax()]
        print(f"  X≥{X:.2f}% {side}: Pmax={b['Pmax']:.2f} n={int(b['n']):>6,} EV={b['ev']:+.4f} "
              f"±{1.96*b['se']:.4f} 胜率={b['win']:.1%} 止盈占比={b['tp']:.1%}")
print("\nTop8:")
print(summ.sort_values("ev", ascending=False).head(8).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
