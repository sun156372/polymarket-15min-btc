"""B+C 组合验证：Maker 入场 + 多档盈亏比 + 衰竭特征（A2 成交带）。

Maker 语义（A2 无盘口，用成交价近似 ±1 tick）：
  买单挂在触发时 best_bid（= px−0.01），之后成交价 ≤ 挂单价 即成交（卖方砸进来）。
  入场 0 费；止盈为挂单（0 费）；止损吃单（付 taker 费）；到期未触按结算（0 费）。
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
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    order = np.argsort(p)
    y = y[order]
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = np.arange(1, len(y) + 1)
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


print("加载 A2 成交带 …", flush=True)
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
        stc = (g.start_ms.iloc[0] + 300_000 - g.ts_ms.to_numpy(float)) / 1000.0
        ts_abs = g.ts_ms.to_numpy(float) / 1000.0
        keep = (stc >= -5) & (stc <= 320)
        if keep.sum() < 20:
            continue
        t, px, stc, ts_abs = t[keep], px[keep], stc[keep], ts_abs[keep]
        won = bool(px[-1] > 0.5) if abs(px[-1] - 0.5) > 0.25 else None
        if won is None and abs(px[int(np.argmin(np.abs(stc)))] - 0.5) > 0.25:
            won = bool(px[int(np.argmin(np.abs(stc)))] > 0.5)
        if won is None:
            continue
        SER.append(dict(market=str(mk), token=str(tk), t=t, px=px, stc=stc, ts=ts_abs, won=won))
print(f"可比序列 {len(SER):,}")

TR = []
for s in SER:
    for i, _j in MD.find_triggers(s["t"], s["px"], s["stc"]):
        TR.append(dict(s=s, i=i, ts=float(s["ts"][i]), market=s["market"]))
TR.sort(key=lambda r: r["ts"])
print(f"触发 {len(TR):,} | 市场 {len({r['market'] for r in TR})}")


def simulate(px, i, won, R, m, entry="maker", fee_rate=tb_core.FEE_RATE):
    n = len(px)
    if entry == "maker":
        L = px[i] - TICK
        j0 = -1
        for k in range(i + 1, n):
            if px[k] <= L:
                j0 = k
                break
        if j0 < 0:
            return ("MISS", np.nan, np.nan, np.nan)
        e, fee_in = L, 0.0
    else:
        e, fee_in, j0 = px[i] + TICK, tb_core.fee(px[i] + TICK, fee_rate), i
        L = e
    if not (0.0 < e < 1.0):
        return ("MISS", np.nan, np.nan, np.nan)
    TP, SL = min(e + m * R, 0.99), max(e - R, 0.01)
    for k in range(j0, n):
        if px[k] <= SL:
            return ("SL", float(px[k]) - e, float(px[k]), fee_in + tb_core.fee(px[k], fee_rate))
        if px[k] >= TP:
            return ("TP", TP - e, TP, fee_in)
    ex = 1.0 if won else 0.0
    return ("SETTLE", ex - e, ex, fee_in)


def summarize(res, tag, R, m):
    n = len(res)
    filled = [r for r in res if r[0] != "MISS"]
    if not filled:
        print(f"{tag:<32} n={n} 全部未成交")
        return None
    net = np.array([r[1] - r[3] for r in filled])
    tp = np.mean([r[0] == "TP" for r in filled])
    be = 1.0 / (1.0 + m)
    se = net.std(ddof=1) / np.sqrt(len(net))
    wins, losses = net[net > 0], net[net <= 0]
    aw = float(wins.mean()) if len(wins) else 0.0
    al = float(losses.mean()) if len(losses) else 0.0
    print(f"{tag:<32} 成交{len(filled)/n:>6.1%} 命中={tp:>6.1%} 平衡={be:>6.1%} "
          f"净EV={net.mean():>+7.4f}±{1.96*se:.4f} 盈/亏={aw:>+6.3f}/{al:>+6.3f}")
    return dict(tag=tag, R=R, m=m, n=n, fill=len(filled) / n, hit=tp, be=be,
                ev=float(net.mean()), lo=float(net.mean() - 1.96 * se), hi=float(net.mean() + 1.96 * se))


print("\n" + "=" * 126)
print("【任务一 + 二】Maker 入场 + 盈亏比网格（A2 全样本，未过滤）  命中=止盈先到比例，平衡=1/(1+m)")
print("=" * 126)
rows = []
for R in (0.05, 0.10, 0.15):
    for m in (0.5, 0.75, 1.0, 1.5, 2.0):
        res = [simulate(r["s"]["px"], r["i"], r["s"]["won"], R, m, "maker") for r in TR]
        s = summarize(res, f"m={m:.2f}:1  R={R:.2f}", R, m)
        if s:
            rows.append(s)
pd.DataFrame(rows).to_csv(OUT / "maker_grid_a2.csv", index=False)

print("\n【对照】Taker 入场（吃 ask + 双边费）")
for m in (0.75, 1.0, 1.5, 2.0):
    res = [simulate(r["s"]["px"], r["i"], r["s"]["won"], 0.10, m, "taker") for r in TR]
    summarize(res, f"[taker] m={m:.2f}:1 R=0.10", 0.10, m)

# ---------------- 任务三：衰竭特征 ----------------
print("\n" + "=" * 126)
print("【任务三】衰竭特征（5s vs 60s 斜率）+ 重训")
print("=" * 126)
F = []
for r in TR:
    s, i = r["s"], r["i"]
    t, px = s["t"], s["px"]
    j60 = MD.win_at(px, t, t[i], 60.0)
    j5 = MD.win_at(px, t, t[i], 5.0)
    j30 = MD.win_at(px, t, t[i], 30.0)
    if j60 < 0:
        continue
    d60 = float(px[j60] - px[i])
    d5 = float(px[j5] - px[i]) if j5 >= 0 else np.nan
    d30 = float(px[j30] - px[i]) if j30 >= 0 else np.nan
    lab = MD.path_label(px, i, float(px[i]))[0]
    F.append(dict(ts=r["ts"], market=r["market"], label=lab, won=int(s["won"]),
                  mid=float(px[i]), sec_from_open=300.0 - float(s["stc"][i]),
                  d60=d60, d30=d30, d5=d5,
                  v5=(d5 / 5.0) if j5 >= 0 else np.nan, v60=d60 / 60.0,
                  decel=((d5 / 5.0) / ((d60 / 60.0) + 1e-9)) if j5 >= 0 else np.nan,
                  slope_diff=(d60 / 60.0 - d5 / 5.0) if j5 >= 0 else np.nan,
                  bounce5=float(px[i] - px[max(j5, 0):i + 1].min()) if j5 >= 0 else np.nan,
                  from_low=float(px[i] - px[max(j60, 0):i + 1].min())))
D = pd.DataFrame(F).sort_values("ts").reset_index(drop=True)
print(f"样本 {len(D)} | 基率 {D.label.mean():.1%}")
n = len(D)
k = int(n * 0.7)
tr, te = D.iloc[:k], D.iloc[k:]
print(f"训练 {len(tr)} / 测试 {len(te)} | 测试基率 {te.label.mean():.3f}")

P = dict(objective="binary", learning_rate=0.04, num_leaves=6, max_depth=3, min_data_in_leaf=25,
         feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, seed=7)
BASE = ["mid", "sec_from_open", "d60", "d30", "d5"]
NEW = ["decel", "slope_diff", "bounce5", "from_low", "v5", "v60"]


def fit(feats, tag):
    ds = lgb.Dataset(tr[feats], tr.label)
    dv = lgb.Dataset(te[feats], te.label, reference=ds)
    m = lgb.train(P, ds, num_boost_round=400, valid_sets=[dv],
                  callbacks=[lgb.early_stopping(60, verbose=False)])
    p = m.predict(te[feats])
    a = auc(te.label, p)
    imp = pd.DataFrame({"feat": feats, "gain": m.feature_importance("gain")})
    imp["gain_pct"] = imp.gain / imp.gain.sum()
    print(f"  {tag:<22} n_feat={len(feats):<3} best_iter={m.best_iteration:<3} 测试AUC={a:.3f} max_p={p.max():.3f}")
    print("     top6:", ", ".join(f"{r.feat} {r.gain_pct:.1%}" for r in imp.nlargest(6, "gain").itertuples()))
    return p, a, imp


p_b, auc_b, _ = fit(BASE, "无衰竭特征")
p_n, auc_n, imp_n = fit(BASE + NEW, "加衰竭特征")
imp_n.sort_values("gain", ascending=False).to_csv(OUT / "importance_exhaust_a2.csv", index=False)

D["p"] = np.nan
D.loc[te.index, "p"] = p_n
mask = D.p >= 0.35
print(f"\n  P≥0.35 子集（测试集内）：n={int(mask.sum())}（{mask.sum()/len(te):.1%}）"
      f" 命中率={D[mask].label.mean():.1%}（测试集整体 {te.label.mean():.1%}）"
      f" | 旧模型 AUC={auc_b:.3f} → 新 {auc_n:.3f}")

sel_ts = set(D.loc[mask, "ts"].tolist())
sel = [r for r in TR if r["ts"] in sel_ts]
print(f"  该子集上的 Maker 网格（触发 {len(sel)}）：")
for R in (0.05, 0.10, 0.15):
    for m in (0.75, 1.0, 1.5):
        res = [simulate(r["s"]["px"], r["i"], r["s"]["won"], R, m, "maker") for r in sel]
        summarize(res, f"  过滤 R={R:.2f} m={m:.2f}", R, m)

print("\n【衰竭特征分桶】")
x = D.dropna(subset=["decel"]).copy()
x["b"] = pd.qcut(x.decel, 5, labels=False, duplicates="drop")
g = x.groupby("b").agg(lo=("decel", "min"), hi=("decel", "max"), n=("label", "size"), hit=("label", "mean"))
print("  decel = 近5s速度 / 60s速度（<1 表示衰竭）：")
for _, r in g.iterrows():
    print(f"    [{r.lo:6.2f} ~ {r.hi:6.2f}] n={int(r.n):<4} 命中={r.hit:>6.1%}")
x["b2"] = pd.qcut(x.slope_diff, 5, labels=False, duplicates="drop")
g2 = x.groupby("b2").agg(lo=("slope_diff", "min"), hi=("slope_diff", "max"), n=("label", "size"), hit=("label", "mean"))
print("  slope_diff = 60s均速 − 5s均速（越大越衰竭）：")
for _, r in g2.iterrows():
    print(f"    [{r.lo:+.4f} ~ {r.hi:+.4f}] n={int(r.n):<4} 命中={r.hit:>6.1%}")
