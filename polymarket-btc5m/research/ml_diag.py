"""ML 诊断：概率分布、校准、单特征分桶命中率、滚动前向验证。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data_probe" / ".pylibs"))
sys.path.insert(0, str(ROOT / "data_source_probe"))
try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
except Exception:  # noqa: BLE001
    pass

import numpy as np
import pandas as pd

import ml_train as MT

OUT = ROOT / "data_source_probe" / "ml"
pd.set_option("display.width", 200)


def buckets(d: pd.DataFrame, col: str, q=5):
    x = d[[col, "label", "pnl_net"]].dropna()
    if len(x) < 20:
        return
    try:
        x["bin"] = pd.qcut(x[col], q, duplicates="drop")
    except ValueError:
        return
    g = x.groupby("bin", observed=True).agg(n=("label", "size"), hit=("label", "mean"), ev=("pnl_net", "mean"))
    print(f"\n  {col} 五分位：")
    for idx, r in g.iterrows():
        print(f"    {str(idx):<26} n={int(r.n):<4} 命中={r.hit:>6.1%} 净EV={r.ev:>+7.4f}")


def walk_forward(src="a2", folds=3):
    d = pd.read_parquet(OUT / f"feat_{src}.parquet").sort_values("ts").reset_index(drop=True)
    feas = MT.FEATS[src]
    n = len(d)
    print(f"\n{'='*96}\n【{src.upper()}】滚动前向验证（{folds} 折，每折训练=此前全部，测试=当期 1/6）")
    rows = []
    for k in range(folds):
        a = int(n * (0.55 + 0.15 * k))
        b = int(n * (0.70 + 0.15 * k))
        tr, te = d.iloc[:a], d.iloc[a:b]
        if len(te) < 40 or te.label.nunique() < 2:
            continue
        vc = int(len(tr) * 0.85)
        ds = MT.lgb.Dataset(tr[feas].iloc[:vc], tr.label.iloc[:vc])
        dv = MT.lgb.Dataset(tr[feas].iloc[vc:], tr.label.iloc[vc:], reference=ds)
        m = MT.lgb.train(MT.PARAMS, ds, num_boost_round=400, valid_sets=[dv],
                         callbacks=[MT.lgb.early_stopping(50, verbose=False)])
        p = m.predict(te[feas])
        auc = MT.auc(te.label, p)
        thr = float(np.quantile(p, 0.90))
        sel = p >= thr
        ev = float(te.pnl_net.to_numpy()[sel].mean()) if sel.sum() else np.nan
        rows.append(dict(fold=k + 1, train_n=len(tr), test_n=len(te), auc=auc,
                         top10_ev=ev, top10_hit=float(te.label.to_numpy()[sel].mean()) if sel.sum() else np.nan,
                         base=float(te.label.mean())))
        print(f"  折{k+1}: 训练{a:<5} 测试{b-a:<4} AUC={auc:.3f} 基率={te.label.mean():.1%} "
              f"| 取概率前10%(n={int(sel.sum())}) 命中={rows[-1]['top10_hit']:.1%} 净EV={ev:+.4f}")
    if rows:
        pd.DataFrame(rows).to_csv(OUT / f"walkforward_{src}.csv", index=False)
        print(f"  AUC 均值 {np.mean([r['auc'] for r in rows]):.3f} | 前10% 净EV 均值 "
              f"{np.nanmean([r['top10_ev'] for r in rows]):+.4f}")


if __name__ == "__main__":
    for src in ("a2", "zenodo"):
        res = MT.run(src)
        p = res["p_te"]
        te = res["te"]
        print(f"\n  [{src}] 测试集概率分布：min={p.min():.3f} p50={np.median(p):.3f} p90={np.percentile(p,90):.3f} "
              f"max={p.max():.3f}  >=0.5 的样本 {int((p>=0.5).sum())}")
        # 校准
        q = pd.qcut(pd.Series(p).rank(method="first"), min(5, len(p) // 8), labels=False)
        cal = pd.DataFrame({"p": p, "q": q, "y": te.label.to_numpy()}).groupby("q", observed=True).agg(
            n=("y", "size"), pred=("p", "mean"), act=("y", "mean"))
        print("  校准（预测 vs 实际）：", " | ".join(
            f"{r.pred:.2f}→{r.act:.2f}(n{int(r.n)})" for _, r in cal.iterrows()))
        for c in ("mid", "n_tr_60s", "sell_ratio_60s", "sec_from_open", "dump_60s", "vol30"):
            if c in te.columns:
                buckets(pd.read_parquet(OUT / f"feat_{src}.parquet"), c)
    walk_forward("a2", 3)
