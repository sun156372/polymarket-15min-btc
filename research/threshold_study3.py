"""只读统计 v3：严格按 SCHEMA.md 提议的口径实算，验证候选样本量级。

关键设计（与文档一致）：
- 深度/价差基线用 **触发时刻之前 300s 的滚动中位**，不用整段市场 LifeTime（后者泄漏未来）。
- 变化率用 logit 差 + 绝对概率点双条件，避免 mid 低位时相对变化率失真。
- 只输出特征，不读 winner/is_winning_outcome 参与筛选；标签仅用于最后打印样本可获得性。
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
df = df.sort_values(["market_slug", "token_id", "captured_at"])

rows = []
for _, g in df.groupby(["market_slug", "token_id"], sort=False):
    g = g.reset_index(drop=True)
    idx = pd.DatetimeIndex(g["captured_at"])
    grid = pd.date_range(idx.min(), idx.max(), freq="1s", tz="UTC")

    def rs(col):
        return pd.Series(g[col].to_numpy(), index=idx).reindex(grid)

    mid, sp, ad, na = rs("mid"), rs("spread"), rs("ask_depth"), rs("n_ask")
    logit = np.log(mid.clip(EPS, 1 - EPS) / (1 - mid.clip(EPS, 1 - EPS)))
    out = g[["market_slug", "coin", "token_id", "outcome", "captured_at", "seconds_to_close",
             "best_bid", "best_ask", "spread", "mid", "ask_depth", "bid_depth", "n_ask", "n_bid",
             "winner", "is_winning_outcome"]].copy()
    out["dlogit_5s"] = (logit - logit.shift(5)).reindex(idx).to_numpy()
    out["dmid_5s"] = (mid - mid.shift(5)).reindex(idx).to_numpy()
    out["mid_lag5"] = mid.shift(5).reindex(idx).to_numpy()
    # 基线：仅用 t 及之前 300s 的滚动中位
    out["base_spread_300s"] = sp.rolling("300s", min_periods=30).median().reindex(idx).to_numpy()
    out["base_ask_depth_300s"] = ad.rolling("300s", min_periods=30).median().reindex(idx).to_numpy()
    out["n_obs_5s"] = mid.rolling("5s", min_periods=1).count().reindex(idx).to_numpy()
    out["baseline_n"] = sp.rolling("300s", min_periods=30).count().reindex(idx).to_numpy()
    rows.append(out)

feat = pd.concat(rows, ignore_index=True)
feat["ask_depth_ratio"] = feat["ask_depth"] / feat["base_ask_depth_300s"].replace(0, np.nan)
feat["spread_ratio"] = feat["spread"] / feat["base_spread_300s"].replace(0, np.nan)

win = feat[(feat.seconds_to_close >= 60) & (feat.seconds_to_close <= 240)]
print(f"窗口 60-240s: {len(win):,} 行 / {win.market_slug.nunique()} 市场 / btc {win[win.coin=='btc'].market_slug.nunique()} 市场")
print(f"n_obs_5s 分布: " + "  ".join(f"p{int(q*100)}={win.n_obs_5s.quantile(q):.0f}" for q in (.05, .25, .5, .75, .95)))
print(f"baseline_n 可用占比(=300s 内 >=30 个观测): {win.baseline_n.notna().mean():.1%}")

DAYS = (feat.captured_at.max() - feat.captured_at.min()).total_seconds() / 86400


def tier(name, dlogit_thr, dmid_thr, depth_thr, n_ask_max, spread_floor, require_ratio):
    sub = win
    m_mid = (sub.mid >= 0.05) & (sub.mid <= 0.95) & (sub.mid_lag5 >= 0.05) & (sub.mid_lag5 <= 0.95)
    m_move = (sub.dlogit_5s <= -dlogit_thr) & (sub.dmid_5s.abs() >= dmid_thr)
    m_spread = sub.spread >= np.maximum(spread_floor, 3 * sub.base_spread_300s)
    m_depth = sub.ask_depth_ratio <= depth_thr
    m_levels = sub.n_ask <= n_ask_max
    vac = m_depth | m_levels | (m_spread if require_ratio else sub.spread >= spread_floor)
    m = m_mid & m_move & vac & (sub.n_obs_5s >= 2)
    c = sub[m]
    if len(c) == 0:
        print(f"\n{name}: 0 行")
        return
    # 冷却：同市场同方向 60s 内只保留第一条（近似贪心：相邻间隔 <60s 的不计新事件）
    c = c.sort_values(["market_slug", "outcome", "captured_at"]).copy()
    c["_gap"] = c.groupby(["market_slug", "outcome"])["captured_at"].diff().dt.total_seconds()
    keep = c[c["_gap"].isna() | (c["_gap"] >= 60)]
    cb = c[c.coin == "btc"]
    print(f"\n{name}")
    print(f"  命中 {len(c):>4} 行 / {c.market_slug.nunique():>3} 市场 / btc {len(cb):>3} 行 {cb.market_slug.nunique():>2} 市场"
          f" | 冷却后 {len(keep):>3} 行 / {keep.market_slug.nunique():>3} 市场 / btc {len(keep[keep.coin=='btc']):>3} 行")
    print(f"  折合每天 {len(c)/DAYS:5.1f} 行（全币种）/ {len(cb)/DAYS:4.1f} 行（btc）")
    print(f"  方向分布={c.outcome.value_counts().to_dict()} | stc 中位={c.seconds_to_close.median():.0f}s"
          f" | spread 中位={c.spread.median():.3f} | depth_ratio 中位={c.ask_depth_ratio.median():.3f}")
    print(f"  [仅样本可获得性] 该方向结算获胜={c.is_winning_outcome.mean():.1%} → 负样本≈{int((~c.is_winning_outcome).sum())} 条")


tier("Tier-L 宽松", 0.7, 0.08, 0.50, 5, 0.06, True)
tier("Tier-M 默认", 1.0, 0.10, 0.30, 3, 0.10, True)
tier("Tier-S 严格", 1.5, 0.15, 0.15, 2, 0.12, True)
