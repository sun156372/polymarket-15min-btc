"""稳健性检查：跨币种同秒相关性会不会让 0.62 的 AUC 虚高？
1) 按市场分组（现状）2) 按小时分组（切断同秒/同小时的跨币种泄漏）3) 只用 BTC
另外做校准：被选中交易的 P 与实际 60 秒上涨率是否一致。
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

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import GroupKFold, KFold  # noqa: E402

ZEN = ROOT / "data_source_probe" / "zen"
FEATS = ["sfo", "stc", "mid", "spread", "spread_ticks", "obi", "bid_depth", "ask_depth",
         "n_bid", "n_ask", "ref_dd_open", "ref_ret_3", "ref_ret_5", "ref_ret_10",
         "ref_ret_30", "ref_ret_60", "ref_ret_180", "ref_amp_5", "ref_zero_5",
         "mid_chg_5", "mid_chg_10", "mom_div", "stall_div"]


def cv(d, groups, n=5):
    X = d[FEATS].replace([np.inf, -np.inf], np.nan).to_numpy()
    y = d["y"].to_numpy().astype(int)
    P = np.full(len(d), np.nan)
    aucs = []
    for tr, te in GroupKFold(n_splits=n).split(X, y, groups):
        m = lgb.LGBMClassifier(n_estimators=250, learning_rate=0.05, num_leaves=15,
                               min_child_samples=30, subsample=0.85, colsample_bytree=0.85,
                               random_state=7, verbose=-1)
        m.fit(X[tr], y[tr])
        P[te] = m.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y[te], P[te]))
    return np.mean(aucs), np.std(aucs), P, aucs


for length in ("15m", "4h"):
    d = pd.read_parquet(ZEN / f"panel_{length}_feat.parquet")
    d = d[d["sfo"] < 180].reset_index(drop=True)
    print(f"===== {length}：{len(d):,} 行 / {d.market.nunique()} 市场；BTC 仅 {d[d.coin=='btc'].market.nunique()} 市场")
    if len(d) < 200:
        continue
    a, s, P, folds = cv(d, d["market"].to_numpy())
    print(f"  按市场分组: AUC {a:.3f} ± {s:.3f}   ({' / '.join(f'{x:.3f}' for x in folds)})")
    d["sec"] = d["market"].str.rsplit("-", n=1).str[-1].astype("int64") + d["sfo"].astype("int64")
    d["hour"] = (d["sec"] // 3600).to_numpy()
    a2, s2, _, f2 = cv(d, d["hour"].to_numpy())
    print(f"  按小时分组: AUC {a2:.3f} ± {s2:.3f}   ({' / '.join(f'{x:.3f}' for x in f2)})")
    b = d[d["coin"] == "btc"].reset_index(drop=True)
    if b.market.nunique() >= 10:
        a3, s3, _, f3 = cv(b, b["market"].to_numpy())
        print(f"  仅 BTC    : AUC {a3:.3f} ± {s3:.3f}   ({' / '.join(f'{x:.3f}' for x in f3)})  n={len(b)}")
    d["P"] = P
    print("  校准（P 十分位 → 实际 60 秒上涨率）：")
    d["bin"] = pd.qcut(d["P"], 5, labels=False, duplicates="drop")
    cal = d.groupby("bin").agg(P均值=("P", "mean"), 实际上涨率=("y", "mean"), n=("y", "size"))
    print(cal.round(3).to_string())
