"""用特征面板训练模型，并导出纯文本 LightGBM 模型（不产生 pickle/joblib）。

用法：
    pip install -r requirements-train.txt      # 比运行环境多装 pandas/pyarrow/scikit-learn
    python shadow/train_export.py --features /path/to/tape_btc5m_feat.parquet
    # 默认输出到 shadow/model_btc5m.txt 与 shadow/model_meta.json，覆盖现有模型前请自行备份

输入面板至少需要这些列：
    feats 24 列（见下面 FEATS）+ y（未来 60 秒 px 是否上涨，0/1 或可转 int）+ market + sfo + px
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
except Exception:  # noqa: BLE001
    pass

HERE = Path(__file__).resolve().parent

# 必须与 shadow/live.py 的 features() 和 daemon 的特征顺序一致
FEATS = ["sfo", "stc", "px", "dpx_5", "dpx_10", "dpx_30", "ret_60",
         "vb_5", "vs_5", "imb_5", "n_5", "avg_sz_5", "maxsz_5", "maker_5", "dnotional_5",
         "vb_10", "vs_10", "imb_10", "n_10", "avg_sz_10",
         "absorb_sell_5", "break_sell_5", "absorb_buy_5", "break_buy_5"]

PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=31,
              min_child_samples=50, subsample=0.85, colsample_bytree=0.85,
              random_state=7, verbose=-1)


def main() -> None:
    ap = argparse.ArgumentParser(description="训练并导出纯文本 LightGBM 模型")
    ap.add_argument("--features", required=True, help="特征面板 parquet 路径")
    ap.add_argument("--out", default=str(HERE), help="输出目录（默认 shadow/）")
    a = ap.parse_args()

    import lightgbm as lgb
    import numpy as np
    import pandas as pd

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(a.features)
    missing = [c for c in FEATS + ["y", "market", "sfo", "px"] if c not in d.columns]
    if missing:
        raise SystemExit(f"特征面板缺少列：{missing}")

    d = d[d["y"].notna() & d["imb_5"].notna()].reset_index(drop=True)
    # 与实盘一致的交易域：只在前三分钟、价格不贴边
    tr = d[(d["sfo"] < 180) & (d["px"] > 0.15) & (d["px"] < 0.85)].reset_index(drop=True)
    if tr.empty:
        raise SystemExit("过滤后训练集为空，请检查 sfo/px/y 列")
    print(f"训练集 {len(tr):,} 行 / {tr['market'].nunique()} 市场 / 正样本 {tr['y'].mean():.1%}")

    X = tr[FEATS].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    y = tr["y"].to_numpy().astype(int)
    m = lgb.LGBMClassifier(**PARAMS)
    m.fit(X, y)
    P = m.predict_proba(X)[:, 1]

    text = m.booster_.model_to_string()
    if "\r" in text:
        raise SystemExit("LightGBM 返回了含 CR 的文本，无法保证跨平台一致")
    if not text.endswith("\n"):
        text += "\n"
    txt_path = out / "model_btc5m.txt"
    with txt_path.open("w", encoding="utf-8", newline="\n") as fh:   # 强制 LF，避免 CRLF 校验失败
        fh.write(text)

    meta = {
        "feats": FEATS,
        "n_train": int(len(tr)),
        "markets": int(tr["market"].nunique()),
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
        "model_file": "model_btc5m.txt",
        "n_trees": int(m.booster_.num_trees()),
        "model_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "lightgbm_version": str(lgb.__version__),
        "python_version": ".".join(map(str, sys.version_info[:3])),
    }
    (out / "model_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")

    # 自检：按运行期的加载方式（字符串 + 归一化换行）重新解析并比对预测
    loaded = lgb.Booster(model_str=text.replace("\r\n", "\n").replace("\r", "\n"))
    diff = float(np.abs(loaded.predict(X[:2000]) - P[:2000]).max())
    if diff > 1e-6:
        raise SystemExit(f"导出的文本模型与训练预测不一致，最大差 {diff:.3g}")
    if loaded.num_feature() != len(FEATS):
        raise SystemExit(f"导出特征数不符：{loaded.num_feature()} vs {len(FEATS)}")

    imp = pd.Series(m.feature_importances_, index=FEATS)
    imp = (imp / imp.sum() * 100).sort_values(ascending=False)
    imp.to_csv(out / "model_importance.csv")
    print("重要性前八：" + "、".join(f"{k} {v:.1f}%" for k, v in imp.head(8).items()))
    print(f"P95 阈值 {meta['p_thr_95']:.3f}（命中 {meta['hit_at_95']:.1%}）、"
          f"P90 阈值 {meta['p_thr_90']:.3f}（命中 {meta['hit_at_90']:.1%}）、基率 {meta['base_rate']:.1%}")
    print(f"已写出 {txt_path}（{len(text):,} 字符 / {meta['n_trees']} 棵树 / sha256 {meta['model_sha256'][:12]}…）")
    print(f"已写出 {out / 'model_meta.json'}")


if __name__ == "__main__":
    main()
