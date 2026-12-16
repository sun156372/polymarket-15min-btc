"""BTC 5m × 逐笔成交：主动流 / 吸收 / 突破 特征 → 单币种 AUC + 半凯莉动态出场。"""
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
TICK = 0.01


def panel() -> pd.DataFrame:
    d = pd.read_parquet(ZEN / "tape_btc5m_1s.parquet")
    out = []
    for (mk, tk), g in d.groupby(["market_id", "token_id"], sort=False):
        g = g.sort_values("sfo").drop_duplicates("sfo").set_index("sfo")
        g = g.reindex(range(300))
        for c in ("px",):
            g[c] = g[c].ffill(limit=5)
        for c in ("vb", "vs", "n", "nb", "ns", "amt", "max_sz"):
            g[c] = g[c].fillna(0.0)
        g["n_maker"] = g["n_maker"].ffill(limit=5)
        px = g["px"]
        r = pd.DataFrame({"px": px, "sfo": g.index, "stc": 300 - g.index})
        for w in (5, 10, 30):
            r[f"dpx_{w}"] = px - px.shift(w)
        for w in (5, 10):
            r[f"vb_{w}"] = g["vb"].rolling(w, min_periods=1).sum()
            r[f"vs_{w}"] = g["vs"].rolling(w, min_periods=1).sum()
            tot = r[f"vb_{w}"] + r[f"vs_{w}"]
            r[f"imb_{w}"] = (r[f"vb_{w}"] - r[f"vs_{w}"]) / (tot + 1e-9)
            r[f"n_{w}"] = g["n"].rolling(w, min_periods=1).sum()
            r[f"avg_sz_{w}"] = tot / r[f"n_{w}"].replace(0, np.nan)
            r[f"maxsz_{w}"] = g["max_sz"].rolling(w, min_periods=1).max()
            r[f"maker_{w}"] = g["n_maker"].rolling(w, min_periods=1).mean()
        r["dnotional_5"] = (g["amt"].rolling(5, min_periods=1).sum())
        # 吸收 vs 突破：卖方主动量大但价格没跌 = 被吸收；价格跌穿 = 突破
        r["absorb_sell_5"] = np.where(r["dpx_5"] > -0.01, r["vs_5"], 0.0)
        r["break_sell_5"] = np.where(r["dpx_5"] < -0.02, r["vs_5"], 0.0)
        r["absorb_buy_5"] = np.where(r["dpx_5"] < 0.01, r["vb_5"], 0.0)
        r["break_buy_5"] = np.where(r["dpx_5"] > 0.02, r["vb_5"], 0.0)
        r["ret_60"] = px / px.shift(60) - 1
        r["fwd60"] = px.shift(-60) - px
        r["y"] = (r["fwd60"] > 0).astype(float).where(r["fwd60"].notna())
        r["market"] = mk
        r["token"] = tk
        out.append(r.reset_index(drop=True))
    f = pd.concat(out, ignore_index=True)
    f = f[(f["px"] > 0.02) & (f["px"] < 0.98)]
    return f


FEATS = ["sfo", "stc", "px", "dpx_5", "dpx_10", "dpx_30", "ret_60",
         "vb_5", "vs_5", "imb_5", "n_5", "avg_sz_5", "maxsz_5", "maker_5", "dnotional_5",
         "vb_10", "vs_10", "imb_10", "n_10", "avg_sz_10",
         "absorb_sell_5", "break_sell_5", "absorb_buy_5", "break_buy_5"]


def train(d: pd.DataFrame, feats):
    X = d[feats].replace([np.inf, -np.inf], np.nan).to_numpy()
    y = d["y"].to_numpy().astype(int)
    g = d["market"].to_numpy()
    P = np.full(len(d), np.nan)
    aucs, imps = [], []
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.04, num_leaves=31,
                               min_child_samples=50, subsample=0.85, colsample_bytree=0.85,
                               random_state=7, verbose=-1)
        m.fit(X[tr], y[tr])
        P[te] = m.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y[te], P[te]))
        imps.append(pd.Series(m.feature_importances_, index=feats))
    return P, aucs, pd.DataFrame(imps).mean()


def sim(d: pd.DataFrame, P: np.ndarray, mode="kelly", frac=0.10, cap=0.25,
        exit_p=0.45, edge=0.03):
    d = d.copy()
    d["P"] = P
    bank, peak, mdd, curve, rows = 1.0, 1.0, 0.0, [], []
    for (mk, tk), g in d.groupby(["market", "token"], sort=False):
        g = g.sort_values("sfo").reset_index(drop=True)
        px = g["px"].to_numpy(); p = g["P"].to_numpy(); sfo = g["sfo"].to_numpy()
        i = 0
        while i < len(g):
            if sfo[i] >= 180 or not np.isfinite(p[i]) or not np.isfinite(px[i]):
                i += 1
                continue
            ask = px[i] + TICK
            if ask >= 0.97 or (p[i] - ask) <= edge:
                i += 1
                continue
            f = max(0.0, min(cap, 0.5 * (p[i] - ask) / (1 - ask))) if mode == "kelly" else frac
            exitp, j, reason = px[min(i + 1, len(g) - 1)] - TICK, min(i + 1, len(g) - 1), "end"
            for k in range(i + 1, len(g)):
                if not np.isfinite(p[k]):
                    continue
                if mode == "kelly" and p[k] < exit_p:
                    exitp, j, reason = px[k] - TICK, k, "signal"
                    break
            pnl = (exitp - ask) - FEE_RATE * ask * (1 - ask)
            bank *= (1 + f * pnl / ask)
            peak = max(peak, bank)
            mdd = min(mdd, bank / peak - 1)
            curve.append(bank)
            rows.append({"pnl": pnl, "f": f, "reason": reason})
            i = j + 1 if j > i else i + 1
    return pd.DataFrame(rows), bank, mdd, np.array(curve)


if __name__ == "__main__":
    cache = ZEN / "tape_btc5m_feat.parquet"
    if cache.exists():
        d = pd.read_parquet(cache)
    else:
        d = panel()
        d.to_parquet(cache, index=False)
    d = d[d["y"].notna() & d["imb_5"].notna()].reset_index(drop=True)
    print(f"面板 {len(d):,} 行 / {d.market.nunique()} 市场 / {d.token.nunique()} token / 正样本 {d.y.mean():.1%}")
    P, aucs, imp = train(d, FEATS)
    print(f"AUC（BTC 5m，按市场 5 折）{np.mean(aucs):.3f} ± {np.std(aucs):.3f}  "
          f"({' / '.join(f'{a:.3f}' for a in aucs)})")
    imp = (imp / imp.sum() * 100).sort_values(ascending=False)
    print("重要性前十：" + "、".join(f"{k} {v:.1f}%" for k, v in imp.head(10).items()))
    imp.to_csv(ZEN / "importance_tape.csv")
    d["P"] = P
    for name, kw in (("固定 1.5:1（10%）", dict(mode="fixed", frac=0.10)),
                     ("半凯莉 + 动态出场", dict(mode="kelly"))):
        t, bank, mdd, curve = sim(d, P, **kw)
        if t.empty:
            print(f"{name}: 无成交"); continue
        pd.Series(curve).to_csv(ZEN / f"curve_tape_{kw['mode']}.csv", index=False)
        print(f"{name}: {len(t)} 笔 | 胜率 {(t.pnl > 0).mean():.1%} | 每份 EV {t.pnl.mean():+.4f} "
              f"| 平均仓位 {t.f.mean():.3f} | 期末 {bank:.3f}x | 回撤 {mdd:.1%} | 出场 {t.reason.value_counts().to_dict()}")
    d[["market", "token", "sfo", "P", "px", "fwd60", "y"]].to_parquet(ZEN / "tape_model.parquet", index=False)
