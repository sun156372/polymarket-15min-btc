"""任务一加强版：用「剩余时间 × 波动率」算出理论公允价值变化，再看实际赔率是滞后、超调还是已定价。"""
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
from scipy.stats import norm  # noqa: E402

DS = ROOT / "data_source_probe"
DAYS = [f"2026-03-{d:02d}" for d in range(6, 20)]

cps = []
for d in DAYS:
    c = pd.read_parquet(DS / "a2" / "ref" / f"crypto_prices_{d}.parquet")
    cps.append(c[c["asset"] == "BTC"])
cp = pd.concat(cps, ignore_index=True)
cp["ts"] = pd.to_datetime(cp["timestamp"], utc=True)
cp = cp.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
cp["sec"] = cp["ts"].dt.tz_convert("UTC").dt.tz_localize(None).astype("datetime64[s]").astype("int64")
r = np.log(cp["close"] / cp["close"].shift(1)).dropna()
sig1 = float(r.std())
print("=" * 100)
print(f"BTC 1 分钟对数收益标准差 σ_1min = {sig1*100:.4f}%（n={len(r):,}，含 120s 空档的样本已跳过）")
print(f"  含义：5 分钟合约开始时，未来 5 分钟的 1σ 波动 ≈ {sig1*np.sqrt(5)*100:.3f}%")

cp = cp.set_index("sec")["close"]
cp.index = cp.index + 60
cp = cp.reindex(range(int(cp.index.min()), int(cp.index.max()) + 61)).ffill()

mk = pd.read_parquet(DS / "a2" / "markets_all.parquet")
mk = mk[(mk["market_type"] == "crypto_5m") & (mk["asset"] == "BTC")].copy()
mk["start_s"] = mk["market_id"].str.rsplit("-", n=1).str[-1].astype("int64")
mk["end_s"] = mk["start_s"] + 300
ref_open = cp.reindex(mk["start_s"].to_numpy()).to_numpy()
mk["ref_open"] = ref_open
mk = mk[np.isfinite(mk["ref_open"])]

panel = pd.read_parquet(DS / "a2" / "ref_panel_causal.parquet")
panel = panel.merge(mk[["market_id", "start_s", "end_s", "ref_open"]], on="market_id", how="inner")
panel["ref_t"] = cp.reindex(panel["sec"].to_numpy()).to_numpy()
panel = panel[np.isfinite(panel["ref_t"])]
panel["tau"] = (panel["end_s"] - panel["sec"]).clip(lower=20)
panel["z"] = np.log(panel["ref_t"] / panel["ref_open"]) / (sig1 * np.sqrt(panel["tau"] / 60.0))
panel["p_model"] = norm.cdf(panel["z"])

panel["dp60"] = panel.groupby("market_id")["price"].diff(60)
panel["dmod60"] = panel.groupby("market_id")["p_model"].diff(60)
panel["fwd"] = panel.groupby("market_id")["price"].shift(-60) - panel["price"]
panel = panel[(panel["sec_from_open"] >= 60) & (panel["sec_from_open"] <= 120)]
sub = panel.dropna(subset=["dp60", "dmod60", "r60"])
sub[["market_id", "sec", "sec_from_open", "stc", "price", "r60", "dp60", "dmod60", "p_model", "fwd"]].to_parquet(DS / "a2" / "mismatch.parquet", index=False)
print(f"\n可用样本 {len(sub):,} 秒 / {sub.market_id.nunique():,} 市场")
print(f"  实测赔率均值 {sub['price'].mean():.3f}  vs  模型公允价值均值 {sub['p_model'].mean():.3f}")
print(f"  同期相关（60s 变化）: 实测 vs 模型 = {np.corrcoef(sub['dp60'], sub['dmod60'])[0,1]:+.4f}")

print("\n" + "=" * 100)
print("回归：实测 60s 赔率变化 ~ 模型公允价值 60s 变化（斜率<1 滞后，=1 已定价，>1 超调）")
print("=" * 100)
sl, ic = np.polyfit(sub["dmod60"], sub["dp60"], 1)
resid = sub["dp60"] - (sl * sub["dmod60"] + ic)
n = len(sub)
se_sl = np.sqrt((resid ** 2).sum() / (n - 2) / ((sub["dmod60"] - sub["dmod60"].mean()) ** 2).sum())
print(f"  斜率 = {sl:+.3f} ± {1.96*se_sl:.3f}   截距 = {ic:+.4f}   R² = {np.corrcoef(sub['dp60'], sub['dmod60'])[0,1]**2:.3f}")

for lo, hi in ((-9, -0.002), (-0.002, -0.001), (-0.001, -0.0005), (-0.0005, 0.0005), (0.0005, 0.001), (0.001, 9)):
    q = sub[(sub["r60"] > lo) & (sub["r60"] <= hi)]
    if len(q) < 100:
        continue
    print(f"  参考价 {lo*100:+.2f}%~{hi*100:+.2f}%: n={len(q):>6,} "
          f"实测Δ={q['dp60'].mean():+.4f} 模型Δ={q['dmod60'].mean():+.4f} "
          f"错配={q['dp60'].mean()-q['dmod60'].mean():+.4f}")

print("\n" + "=" * 100)
print("按「实测 − 模型」分组，看之后 60 秒赔率往哪走（正=实测偏高，应看跌）")
print("=" * 100)
sub = sub.assign(mis=sub["dp60"] - sub["dmod60"])

f = sub.dropna(subset=["fwd"])
f = f[f["price"].between(0.05, 0.95)]
for q in (0.1, 0.3, 0.5, 0.7, 0.9):
    pass
f = f.assign(bucket=pd.qcut(f["mis"], 5, labels=False, duplicates="drop"))
print(f"  样本 {len(f):,} 秒")
for b, g in f.groupby("bucket"):
    print(f"  错配分组 {b+1}/5（错配中位 {g['mis'].median():+.4f}）: n={len(g):>6,} "
          f"之后 60s 赔率变化均值 = {g['fwd'].mean():+.4f}")
print("\n  注：fwd 为同市场 60 秒后的成交价差，正号=赔率上升。")
