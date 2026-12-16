"""15m / 4h：组外 AUC + 半凯莉 + 模型驱动动态出场，对照固定 1.5:1。"""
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
from sklearn.model_selection import GroupKFold  # noqa: E402

ZEN = ROOT / "data_source_probe" / "zen"
FEE_RATE = 0.07
FEATS = ["sfo", "stc", "mid", "spread", "spread_ticks", "obi", "bid_depth", "ask_depth",
         "n_bid", "n_ask", "ref_dd_open", "ref_ret_3", "ref_ret_5", "ref_ret_10",
         "ref_ret_30", "ref_ret_60", "ref_ret_180", "ref_amp_5", "ref_zero_5",
         "mid_chg_5", "mid_chg_10", "mom_div", "stall_div"]


def train(d: pd.DataFrame):
    X = d[FEATS].replace([np.inf, -np.inf], np.nan).to_numpy()
    y = d["y"].to_numpy().astype(int)
    g = d["market"].to_numpy()
    P = np.full(len(d), np.nan)
    aucs, iters = [], []
    imp = []
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15,
                               min_child_samples=30, subsample=0.85, colsample_bytree=0.85,
                               random_state=7, verbose=-1)
        m.fit(X[tr], y[tr], eval_set=[(X[te], y[te])], eval_metric="auc",
              callbacks=[lgb.early_stopping(40, verbose=False)])
        P[te] = m.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y[te], P[te]))
        iters.append(m.best_iteration_)
        imp.append(pd.Series(m.feature_importances_, index=FEATS))
    print(f"  AUC {np.mean(aucs):.3f} ± {np.std(aucs):.3f} | 各折 " +
          " / ".join(f"{a:.3f}" for a in aucs) + f" | 树数中位 {int(np.median(iters))}")
    imp = pd.DataFrame(imp).mean()
    imp = (imp / imp.sum() * 100).sort_values(ascending=False)
    print("  重要性前八：" + "、".join(f"{k} {v:.1f}%" for k, v in imp.head(8).items()))
    return P, imp


def sim(d: pd.DataFrame, P: np.ndarray, mode: str, frac=0.10, cap=0.25,
        exit_p=0.45, edge=0.03, R=0.10, m=1.5):
    d = d.copy()
    d["P"] = P
    bank, peak, mdd, curve, rows = 1.0, 1.0, 0.0, [], []
    for mid, g in d.groupby("market", sort=False):
        g = g.sort_values("sfo").reset_index(drop=True)
        ask = g["ask"].to_numpy(); bid = g["bid"].to_numpy()
        p = g["P"].to_numpy(); sfo = g["sfo"].to_numpy()
        i = 0
        while i < len(g):
            if sfo[i] >= 180 or not np.isfinite(p[i]) or not np.isfinite(ask[i]) \
                    or ask[i] >= 0.98 or (p[i] - ask[i]) <= edge:
                i += 1
                continue
            q = float(ask[i])
            exitp, j, reason = float(bid[min(i + 1, len(g) - 1)]), min(i + 1, len(g) - 1), "end"
            if mode == "kelly":
                f = max(0.0, min(cap, 0.5 * (p[i] - q) / (1 - q)))
                for k in range(i + 1, len(g)):
                    if not np.isfinite(p[k]):
                        continue
                    if p[k] < exit_p:
                        exitp, j, reason = float(bid[k]), k, "signal"
                        break
                else:
                    exitp, j = float(bid[-1]), len(g) - 1
            else:
                f = frac
                tp, sl = q + m * R, q - R
                for k in range(i + 1, len(g)):
                    if bid[k] >= tp:
                        exitp, j, reason = tp, k, "tp"
                        break
                    if bid[k] <= sl:
                        exitp, j, reason = sl, k, "sl"
                        break
                else:
                    exitp, j = float(bid[-1]), len(g) - 1
            pnl = (exitp - q) - FEE_RATE * q * (1 - q)
            ret = f * pnl / q
            bank *= (1 + ret)
            peak = max(peak, bank)
            mdd = min(mdd, bank / peak - 1)
            curve.append(bank)
            rows.append({"market": mid, "entry": q, "exit": exitp, "f": f, "pnl": pnl, "reason": reason})
            i = j + 1 if j > i else i + 1
    return pd.DataFrame(rows), bank, mdd, np.array(curve)


if __name__ == "__main__":
    for length in ("15m", "4h"):
        d = pd.read_parquet(ZEN / f"panel_{length}_feat.parquet")
        d = d[d["sfo"] < 180].reset_index(drop=True)
        print(f"===== {length}：{len(d):,} 行 / {d.market.nunique()} 市场 / 正样本 {d.y.mean():.1%}")
        P, imp = train(d)
        imp.to_csv(ZEN / f"importance_{length}.csv")
        print(f"  P 分布：p50 {np.nanmedian(P):.3f} | p90 {np.nanpercentile(P, 90):.3f} | max {np.nanmax(P):.3f}")
        for name, kw in (("固定 1.5:1（10% 仓位）", dict(mode="fixed", frac=0.10)),
                         ("半凯莉 + 动态出场", dict(mode="kelly"))):
            t, bank, mdd, curve = sim(d, P, **kw)
            if t.empty:
                print(f"  {name}: 无成交"); continue
            pd.Series(curve).to_csv(ZEN / f"curve_{length}_{kw['mode']}.csv", index=False)
            print(f"  {name}: {len(t)} 笔 | 胜率 {(t.pnl > 0).mean():.1%} | 每份 EV {t.pnl.mean():+.4f} "
                  f"| 平均仓位 {t.f.mean():.3f} | 期末 {bank:.3f}x | 回撤 {mdd:.1%} | 出场 {t.reason.value_counts().to_dict()}")
