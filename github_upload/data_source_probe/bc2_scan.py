"""Maker + 指定盈亏比：用「交易结果」当标签重训模型，看模型过滤能否把 EV 推过 0。

特征在脚本内直接由成交轨迹重建（不复用 feat_a2.parquet，避免触发时刻错位）。
"""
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

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import ml_dataset as MD  # noqa: E402
import tb_core  # noqa: E402

OUT = ROOT / "data_source_probe" / "ml"
TICK = 0.01
A2 = ROOT / "data_source_probe" / "a2"


def auc(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    o = np.argsort(p)
    y = y[o]
    n1, n0 = y.sum(), len(y) - y.sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = np.arange(1, len(y) + 1)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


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
        sell = (g.side.astype(str).str.upper() == "SELL").to_numpy()
        stc = (g.start_ms.iloc[0] + 300_000 - g.ts_ms.to_numpy(float)) / 1000.0
        ts_abs = g.ts_ms.to_numpy(float) / 1000.0
        keep = (stc >= -5) & (stc <= 320)
        if keep.sum() < 20:
            continue
        t, px, sz, sell, stc, ts_abs = t[keep], px[keep], sz[keep], sell[keep], stc[keep], ts_abs[keep]
        won = bool(px[-1] > 0.5) if abs(px[-1] - 0.5) > 0.25 else None
        if won is None and abs(px[int(np.argmin(np.abs(stc)))] - 0.5) > 0.25:
            won = bool(px[int(np.argmin(np.abs(stc)))] > 0.5)
        if won is None:
            continue
        SER.append(dict(market=str(mk), token=str(tk), t=t, px=px, sz=sz, sell=sell,
                        stc=stc, ts=ts_abs, won=won))


def feats(s, i):
    t, px, sz, sell, ts = s["t"], s["px"], s["sz"], s["sell"], s["ts"]
    ti, mid = t[i], px[i]

    def lag(sec):
        j = np.searchsorted(t, ti - sec, side="right") - 1
        return px[j] if j >= 0 and ti - t[j] <= 120 else np.nan

    m60, m30, m5 = lag(60), lag(30), lag(5)
    d60, d30, d5 = mid - m60, mid - m30, mid - m5
    v60, v5 = d60 / 60.0, d5 / 5.0
    decel = v5 / v60 if np.isfinite(v5) and np.isfinite(v60) and abs(v60) > 1e-9 else np.nan
    w60 = (t >= ti - 60) & (t <= ti)
    w5 = (t >= ti - 5) & (t <= ti)
    w30 = (t >= ti - 30) & (t <= ti)
    n60, n5 = int(w60.sum()), int(w5.sum())
    ret30 = np.diff(px[w30]) if w30.sum() > 2 else np.array([0.0])
    return dict(
        mid=mid, sec_from_open=300.0 - s["stc"][i], sec_to_close=s["stc"][i],
        dump_60s=d60, dump_30s=d30, dump_5s=d5, dump_speed=v60, decel=decel,
        vol30=float(np.std(ret30)) if len(ret30) > 1 else 0.0,
        n_tr_60s=n60, n_tr_5s=n5, rate_ratio=(n5 / 5.0) / (n60 / 60.0) if n60 else np.nan,
        avg_size_60s=float(sz[w60].mean()) if n60 else np.nan,
        med_size_60s=float(np.median(sz[w60])) if n60 else np.nan,
        sell_ratio_60s=float(sell[w60].mean()) if n60 else np.nan,
        sell_ratio_5s=float(sell[w5].mean()) if n5 else np.nan,
        hour_utc=(float(ts[i]) % 86400.0) / 3600.0,
        from_low=mid - float(px[max(0, i - 60):i + 1].min()),
    )


TR = []
for s in SER:
    for i, _ in MD.find_triggers(s["t"], s["px"], s["stc"]):
        r = dict(s=s, i=i, ts=float(s["ts"][i]), market=s["market"], token=s["token"])
        r.update(feats(s, i))
        TR.append(r)
TR.sort(key=lambda r: r["ts"])
print(f"序列 {len(SER):,} | 触发 {len(TR):,}")

FEATS = ["mid", "sec_from_open", "sec_to_close", "dump_60s", "dump_30s", "dump_5s", "dump_speed", "decel",
         "vol30", "n_tr_60s", "n_tr_5s", "rate_ratio", "avg_size_60s", "med_size_60s",
         "sell_ratio_60s", "sell_ratio_5s", "hour_utc", "from_low"]
X = pd.DataFrame([{k: r[k] for k in FEATS} for r in TR]).astype(float)
print(f"特征矩阵 {X.shape} | NaN 比例 {X.isna().mean().mean():.3f}")


def trade(px, i, won, R, m):
    n = len(px)
    L = px[i] - TICK
    j0 = -1
    for k in range(i + 1, n):
        if px[k] <= L:
            j0 = k
            break
    if j0 < 0:
        return "MISS", np.nan
    e = L
    if not (0.0 < e < 1.0):
        return "MISS", np.nan
    TP, SL = min(e + m * R, 0.99), max(e - R, 0.01)
    for k in range(j0, n):
        if px[k] <= SL:
            return "SL", float(px[k]) - e - tb_core.fee(px[k])
        if px[k] >= TP:
            return "TP", TP - e
    return "SETTLE", (1.0 if won else 0.0) - e


P = dict(objective="binary", learning_rate=0.04, num_leaves=8, max_depth=3, min_data_in_leaf=20,
         feature_fraction=0.85, bagging_fraction=0.85, bagging_freq=1, lambda_l2=5.0, seed=7, verbose=-1)

print("\n" + "=" * 116)
print("标签 = 该结构下「先到止盈」；时间 70/30，早停用训练集尾部 15%（测试集不参与）")
print("=" * 116)
rows = []
for R, m in ((0.05, 0.5), (0.10, 1.0), (0.10, 1.5), (0.05, 1.0), (0.10, 0.75)):
    out = [trade(r["s"]["px"], r["i"], r["s"]["won"], R, m) for r in TR]
    reason = np.array([o[0] for o in out])
    net = np.array([o[1] for o in out], float)
    filled = reason != "MISS"
    y = (reason == "TP").astype(int)
    n = len(TR)
    k, kk = int(n * 0.7), int(int(n * 0.7) * 0.85)
    d = X.copy()
    d["y"], d["net"], d["filled"] = y, net, filled
    tr, te = d.iloc[:k], d.iloc[k:]
    ds = lgb.Dataset(tr[FEATS].iloc[:kk], tr.y.iloc[:kk])
    dv = lgb.Dataset(tr[FEATS].iloc[kk:], tr.y.iloc[kk:], reference=ds)
    mod = lgb.train(P, ds, 400, valid_sets=[dv], callbacks=[lgb.early_stopping(50, verbose=False)])
    p = mod.predict(te[FEATS])
    be = 1.0 / (1.0 + m)
    print(f"\nm={m:.2f}:1 R={R:.2f} | 全样本命中 {y.mean():.1%}/平衡 {be:.1%} | "
          f"测试 AUC={auc(te.y, p):.3f} (best_iter={mod.best_iteration}, p 区间 {p.min():.3f}~{p.max():.3f})")
    for thr in (0.0, 0.4, 0.45, 0.5):
        sel = (p >= thr) & te.filled.to_numpy()
        if sel.sum() < 15:
            print(f"   P≥{thr:.2f}: n={int(sel.sum())} 样本不足，跳过")
            continue
        hit = float(te.y.to_numpy()[sel].mean())
        ev = float(te.net.to_numpy()[sel].mean())
        se = float(np.nanstd(te.net.to_numpy()[sel], ddof=1) / np.sqrt(sel.sum()))
        tag = "✅ 转正" if ev > 0 else ("≈平衡" if ev > -0.005 else "")
        print(f"   P≥{thr:.2f}: n={int(sel.sum()):<4} 命中={hit:>6.1%} (平衡 {be:.1%}) "
              f"净EV={ev:>+7.4f}±{1.96*se:.4f} {tag}")
        rows.append(dict(R=R, m=m, thr=thr, n=int(sel.sum()), hit=hit, be=be, ev=ev, ci=1.96 * se,
                         base_hit=float(y.mean()), auc=auc(te.y, p)))
pd.DataFrame(rows).to_csv(OUT / "maker_filtered_a2.csv", index=False)
print(f"\n保存 → {OUT / 'maker_filtered_a2.csv'}")
