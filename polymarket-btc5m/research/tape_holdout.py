"""时间外推检验：用前 14 天训练、最后 5 天测试；费用按官方口径双边各收一次。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data_probe" / ".pylibs"))
try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
except Exception:  # noqa: BLE001
    pass

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

sys.path.insert(0, str(ROOT / "data_source_probe"))
from tape_ml import FEATS  # noqa: E402

ZEN = ROOT / "data_source_probe" / "zen"
TICK, RATE = 0.01, 0.07

d = pd.read_parquet(ZEN / "tape_btc5m_feat.parquet")
d = d[d["y"].notna() & d["imb_5"].notna()].reset_index(drop=True)
d["start"] = d["market"].str.rsplit("-", n=1).str[-1].astype("int64")
d["day"] = (d["start"] // 86400 - d["start"].min() // 86400).astype(int)
d = d[(d["sfo"] < 180) & (d["px"] > 0.15) & (d["px"] < 0.85)].reset_index(drop=True)
split_day = 14
tr = d[d["day"] < split_day]
te = d[d["day"] >= split_day].copy()
print(f"训练 {len(tr):,} 行 / {tr.market.nunique()} 市场（前 {split_day} 天）")
print(f"测试 {len(te):,} 行 / {te.market.nunique()} 市场（后 {d.day.max()-split_day+1} 天）")

X_tr = tr[FEATS].replace([np.inf, -np.inf], np.nan).to_numpy()
X_te = te[FEATS].replace([np.inf, -np.inf], np.nan).to_numpy()
m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                       min_child_samples=50, subsample=0.85, colsample_bytree=0.85,
                       random_state=7, verbose=-1)
m.fit(X_tr, tr["y"].to_numpy().astype(int))
te["P"] = m.predict_proba(X_te)[:, 1]
auc = roc_auc_score(te["y"], te["P"])
print(f"时间外推 AUC = {auc:.3f}（训练期内 AUC "
      f"{roc_auc_score(tr['y'], m.predict_proba(X_tr)[:, 1]):.3f}）")


def ev(g, fee_sides=2):
    p = g["px"]
    return (g["fwd60"] - 2 * TICK - fee_sides * RATE * p * (1 - p)).mean()


print("\n=== 测试期：按 P 分档（买 ask、60 秒后卖 bid、双边手续费）")
te["bin"] = pd.qcut(te["P"], 5, labels=False, duplicates="drop")
tab = te.groupby("bin").agg(P=("P", "mean"), 命中=("y", "mean"), 位移=("fwd60", "mean"), n=("y", "size"))
tab["EV(单边费)"] = [ev(te[te["bin"] == b], 1) for b in tab.index]
tab["EV(双边费)"] = [ev(te[te["bin"] == b], 2) for b in tab.index]
print(tab.round(4).to_string())

top = te[te["P"] >= te["P"].quantile(0.9)]
print(f"\n前 10% 分位：n={len(top):,} 命中 {top['y'].mean():.1%} 平均位移 {top['fwd60'].mean():+.4f} "
      f"| EV 单边费 {ev(top, 1):+.4f} 双边费 {ev(top, 2):+.4f}")
print(f"前 5% 分位：n={len(te[te['P']>=te['P'].quantile(0.95)]):,} "
      f"EV 双边费 {ev(te[te['P']>=te['P'].quantile(0.95)], 2):+.4f}")

print("\n=== 对照：不做模型，只用主动流不平衡 imb_5")
for thr in (0.0, 0.2, 0.4):
    s = te[te["imb_5"] > thr]
    print(f"  imb_5 > {thr:.1f}: n={len(s):>7,} 命中 {s['y'].mean():.1%} 位移 {s['fwd60'].mean():+.4f} EV(双边) {ev(s, 2):+.4f}")
