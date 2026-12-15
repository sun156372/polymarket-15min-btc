"""用全量面板训练最终模型并落盘（shadow 实盘影子测试用同一套特征）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data_probe" / ".pylibs"))
try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
except Exception:  # noqa: BLE001
    pass

import joblib  # noqa: E402
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(ROOT / "data_source_probe"))
from tape_ml import ZEN, FEATS  # noqa: E402

OUT = ROOT / "data_source_probe" / "shadow"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    d = pd.read_parquet(ZEN / "tape_btc5m_feat.parquet")
    d = d[d["y"].notna() & d["imb_5"].notna()].reset_index(drop=True)
    # 与实盘一致的交易域：只在前三分钟、价格不贴边
    tr = d[(d["sfo"] < 180) & (d["px"] > 0.15) & (d["px"] < 0.85)].reset_index(drop=True)
    print(f"训练集 {len(tr):,} 行 / {tr.market.nunique()} 市场")

    X = tr[FEATS].replace([np.inf, -np.inf], np.nan).to_numpy()
    y = tr["y"].to_numpy().astype(int)
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                           min_child_samples=50, subsample=0.85, colsample_bytree=0.85,
                           random_state=7, verbose=-1)
    m.fit(X, y)
    P = m.predict_proba(X)[:, 1]

    meta = {
        "feats": FEATS,
        "n_train": int(len(tr)),
        "markets": int(tr.market.nunique()),
        "p_thr_90": float(np.quantile(P, 0.90)),
        "p_thr_95": float(np.quantile(P, 0.95)),
        "p_max_train": float(P.max()),
        "base_rate": float(y.mean()),
        "hit_at_95": float(y[P >= np.quantile(P, 0.95)].mean()),
        "hit_at_90": float(y[P >= np.quantile(P, 0.90)].mean()),
        "tick": 0.01,
        "fee_rate": 0.07,
        "entry_sfo_max": 180,
        "px_lo": 0.15,
        "px_hi": 0.85,
        "hold_s": 60,
        "trained_at": pd.Timestamp.now("UTC").isoformat(),
    }
    joblib.dump(m, OUT / "model_btc5m.joblib", compress=3)
    (OUT / "model_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    imp = pd.Series(m.feature_importances_, index=FEATS)
    imp = (imp / imp.sum() * 100).sort_values(ascending=False)
    imp.to_csv(OUT / "model_importance.csv")
    print(f"P95 阈值 {meta['p_thr_95']:.3f}（命中 {meta['hit_at_95']:.1%}）、"
          f"P90 阈值 {meta['p_thr_90']:.3f}（命中 {meta['hit_at_90']:.1%}）、基率 {meta['base_rate']:.1%}")
    print("重要性前八：" + "、".join(f"{k} {v:.1f}%" for k, v in imp.head(8).items()))
    print(f"maker_5 权重 {imp['maker_5']:.2f}%  → 实盘用近似口径影响有限")
    print("已保存", OUT / "model_btc5m.joblib")


if __name__ == "__main__":
    main()
