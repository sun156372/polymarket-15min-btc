"""只读统计：为 schema 的初版阈值提供数据分布依据。

不写任何数据集、不落盘、不涉及入场/出场逻辑。
输出：时间戳精度、spread/深度/失衡/变化率的分位数、真空的到期时间聚类、
      以及若干阈值组合下的候选样本量与标签分布（仅用于评估样本量是否够）。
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

p = sorted((ROOT / "data_source_probe").rglob("updown_5m.parquet"))[0]
df = pd.read_parquet(p)
print("dtypes:\n", df.dtypes.to_string())

sample = df["bid_prices"].iloc[0]
print(f"\nlist 列类型: {type(sample)} | len={len(sample) if hasattr(sample, '__len__') else 'n/a'} | 前3={sample if not hasattr(sample, '__len__') else sample[:3]}")


def arr(v):
    if isinstance(v, str):
        return np.array([float(x) for x in v.strip("[]").split(",") if x.strip()])
    return np.asarray(v, dtype=float)


df["n_bid"] = df["bid_prices"].map(lambda v: len(arr(v)))
df["n_ask"] = df["ask_prices"].map(lambda v: len(arr(v)))
df["bid_depth"] = df["bid_sizes"].map(lambda v: float(np.sum(arr(v))))
df["ask_depth"] = df["ask_sizes"].map(lambda v: float(np.sum(arr(v))))
df["spread"] = df["best_ask"] - df["best_bid"]
df["mid"] = (df["best_bid"] + df["best_ask"]) / 2
df["imbalance"] = (df["bid_depth"] - df["ask_depth"]) / (df["bid_depth"] + df["ask_depth"])
df["one_sided"] = (df["n_bid"] == 0) | (df["n_ask"] == 0)

q = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99]
for col in ("spread", "bid_depth", "ask_depth", "imbalance", "seconds_to_close"):
    s = df[col].replace([np.inf, -np.inf], np.nan)
    print(f"\n{col} 分位: " + "  ".join(f"p{int(x*100)}={s.quantile(x):.4g}" for x in q))
    print(f"   mean={s.mean():.4g}  nan={s.isna().sum():,}")

print(f"\n单侧空簿: {df['one_sided'].mean():.2%} ({int(df['one_sided'].sum()):,})  "
      f"bid空={int((df['n_bid']==0).sum()):,} ask空={int((df['n_ask']==0).sum()):,}")
print("档位数: n_bid p50=%.0f p90=%.0f | n_ask p50=%.0f p90=%.0f"
      % (df.n_bid.median(), df.n_bid.quantile(.9), df.n_ask.median(), df.n_ask.quantile(.9)))

# ---- 时间变化率：按 (market_slug, token_id) 分组，秒栅格 reindex 后做时间平移 ----
df = df.sort_values(["market_slug", "token_id", "captured_at"])
frames = []
for (slug, tok), g in df.groupby(["market_slug", "token_id"], sort=False):
    g = g.reset_index(drop=True)
    idx = pd.DatetimeIndex(g["captured_at"])
    grid = pd.date_range(idx.min(), idx.max(), freq="1s", tz="UTC")
    mid = pd.Series(g["mid"].to_numpy(), index=idx).reindex(grid)
    ad = pd.Series(g["ask_depth"].to_numpy(), index=idx).reindex(grid)
    bd = pd.Series(g["bid_depth"].to_numpy(), index=idx).reindex(grid)
    sp = pd.Series(g["spread"].to_numpy(), index=idx).reindex(grid)
    out = g.copy()
    for lag in (1, 5, 10, 30):
        out[f"mid_ret_{lag}s"] = (mid / mid.shift(lag) - 1).reindex(idx).to_numpy()
        out[f"dmid_{lag}s"] = (mid - mid.shift(lag)).reindex(idx).to_numpy()
        out[f"ask_depth_ret_{lag}s"] = (ad / ad.shift(lag) - 1).reindex(idx).to_numpy()
        out[f"bid_depth_ret_{lag}s"] = (bd / bd.shift(lag) - 1).reindex(idx).to_numpy()
        out[f"dspread_{lag}s"] = (sp - sp.shift(lag)).reindex(idx).to_numpy()
    out["has_1s"] = mid.shift(1).reindex(idx).notna().to_numpy()
    out["has_5s"] = mid.shift(5).reindex(idx).notna().to_numpy()
    out["has_10s"] = mid.shift(10).reindex(idx).notna().to_numpy()
    frames.append(out)

d = pd.concat(frames, ignore_index=True)
print(f"\n可比样本: 有 t-1s 的 {d['has_1s'].mean():.1%} | t-5s 的 {d['has_5s'].mean():.1%} | t-10s 的 {d['has_10s'].mean():.1%}")

for lag in (1, 5, 10, 30):
    s = d[f"mid_ret_{lag}s"].abs().replace([np.inf, -np.inf], np.nan).dropna()
    a = d[f"dmid_{lag}s"].abs().dropna()
    print(f"|mid_ret_{lag}s| p50={s.median():.3f} p90={s.quantile(.9):.3f} p99={s.quantile(.99):.3f} p999={s.quantile(.999):.3f}"
          f" | |dmid| p90={a.quantile(.9):.3f} p99={a.quantile(.99):.3f}")

print("\n真空与到期距离（spread>=0.04 的行按 seconds_to_close 分桶）:")
df2 = d.copy()
df2["stc_bucket"] = pd.cut(df2["seconds_to_close"], [-1, 15, 30, 60, 120, 180, 240, 300],
                           labels=["0-15", "16-30", "31-60", "61-120", "121-180", "181-240", "241-300"])
wide = df2[df2["spread"] >= 0.04]
tot = df2.groupby("stc_bucket", observed=True).size()
hit = wide.groupby("stc_bucket", observed=True).size().reindex(tot.index).fillna(0)
for b in tot.index:
    print(f"  stc {b:>8}: 行数={int(tot[b]):>6}  spread>=0.04 占 {hit[b]/max(tot[b],1):6.2%}")
print(f"  spread>=0.05 占全表 {len(df2[df2.spread>=0.05])/len(df2):.2%}; ask_depth<=1000 占 {len(df2[df2.ask_depth<=1000])/len(df2):.2%}")

# ---- 阈值组合下的候选量（仅统计，不做策略）----
print("\n候选窗口计数（window = 60 <= seconds_to_close <= 240）:")
w = d[(d.seconds_to_close >= 60) & (d.seconds_to_close <= 240)]
rows = []
for vac_name, vac in [
    ("spread>=0.04", w.spread >= 0.04),
    ("spread>=0.05", w.spread >= 0.05),
    ("ask_depth<=p10", w.ask_depth <= w.ask_depth.quantile(0.10)),
    ("n_ask<=2", w.n_ask <= 2),
    ("spread>=0.04 | ask_depth<=p10", (w.spread >= 0.04) | (w.ask_depth <= w.ask_depth.quantile(0.10))),
]:
    for ext_name, ext in [
        ("|ret5|>=0.05", w["mid_ret_5s"].abs() >= 0.05),
        ("|ret5|>=0.08", w["mid_ret_5s"].abs() >= 0.08),
        ("|ret10|>=0.10", w["mid_ret_10s"].abs() >= 0.10),
    ]:
        m = vac & ext
        rows.append((vac_name, ext_name, int(m.sum()), int(w[m].market_slug.nunique())))
for r in rows:
    print(f"  {r[0]:<32} {r[1]:<14} 行={r[2]:>5}  市场={r[3]:>4}")

# 信号出现后 60s 内是否发生反向修正（描述性：仅说明正负样本是否存在）
print("\n[描述性，仅看样本可获得性] 以 |ret5|>=0.08 且 spread>=0.04 为候选，窗口内 60<=stc<=240：")
cand = w[(w["mid_ret_5s"].abs() >= 0.08) & (w.spread >= 0.04)]
print(f"  候选行={len(cand):,} 市场={cand.market_slug.nunique()} 方向分布={cand.outcome.value_counts().to_dict()}")
print(f"  结算 winner 分布={cand.winner.value_counts().to_dict()}")
print(f"  该候选方向最终获胜占比={(cand.is_winning_outcome).mean():.2%}  → 负样本量≈{int((~cand.is_winning_outcome).sum()):,}")
