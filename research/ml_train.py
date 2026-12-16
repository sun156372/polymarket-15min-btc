"""LightGBM：用盘口/成交特征预测「先摸到 +0.20」的概率，并检验概率阈值能否把 EV 转正。

切分：按 ts 时间顺序 前 70% 训练 / 后 30% 测试，绝不 shuffle。
标签：触发后 +0.20 先于 -0.10 = 1（用户定义）。
EV：同一路径上 tb_core 的吃单 +0.20/-0.10 净盈亏（扣费）。
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data_probe" / ".pylibs"))
try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
except Exception:  # noqa: BLE001
    pass

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

warnings.filterwarnings("ignore")
OUT = ROOT / "data_source_probe" / "ml"

FEATS = {
    "zenodo": ["sec_from_open", "mid", "spread", "spread_base", "imb", "depth_rel", "bd", "ad",
               "nb", "na", "book_rate", "dump_60s", "dump_speed", "dump_30s", "dump_5s", "decel",
               "vol30", "vol300", "twin_mid", "cross_gap", "twin_imb"],
    "a2": ["sec_from_open", "mid", "dump_60s", "dump_speed", "dump_30s", "dump_5s", "decel", "vol30",
           "n_tr_60s", "avg_size_60s", "med_size_60s", "big_share_60s", "n_tr_5s", "rate_ratio",
           "sell_ratio_60s", "sell_ratio_5s", "avg_size_5s", "hour_utc"],
}

PARAMS = dict(objective="binary", learning_rate=0.04, num_leaves=6, max_depth=3,
              min_data_in_leaf=25, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
              lambda_l2=5.0, verbose=-1, seed=7, deterministic=True)


def auc(y, p):
    return float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan")


def fit(src: str, seed_shift: int = 0):
    d = pd.read_parquet(OUT / f"feat_{src}.parquet").sort_values("ts").reset_index(drop=True)
    feas = FEATS[src]
    n = len(d)
    cut = int(n * 0.7)
    tr, te = d.iloc[:cut], d.iloc[cut:]
    X, y = d[feas], d.label.astype(int)
    Xtr, ytr = X.iloc[:cut], y.iloc[:cut]
    Xte, yte = X.iloc[cut:], y.iloc[cut:]
    # 训练集内部再切出最后 15% 做早停，避免用测试集调参
    vc = int(len(Xtr) * 0.85)
    ds_tr = lgb.Dataset(Xtr.iloc[:vc], ytr.iloc[:vc])
    ds_va = lgb.Dataset(Xtr.iloc[vc:], ytr.iloc[vc:], reference=ds_tr)
    params = dict(PARAMS, seed=PARAMS["seed"] + seed_shift)
    m = lgb.train(params, ds_tr, num_boost_round=600, valid_sets=[ds_va],
                  callbacks=[lgb.early_stopping(60, verbose=False)])
    p_tr, p_te = m.predict(Xtr), m.predict(Xte)
    rng = np.random.default_rng(11 + seed_shift)
    y_sh = ytr.sample(frac=1.0, random_state=int(rng.integers(1e6))).to_numpy()
    m_sh = lgb.train(params, lgb.Dataset(Xtr, y_sh), num_boost_round=max(m.best_iteration, 50))
    rep = dict(
        src=src, n=n, n_tr=len(Xtr), n_te=len(Xte), base=float(y.mean()), base_te=float(yte.mean()),
        auc_tr=auc(ytr, p_tr), auc_te=auc(yte, p_te), auc_shuffle=auc(yte, m_sh.predict(Xte)),
        logloss_te=float(log_loss(yte, p_te)), brier_te=float(brier_score_loss(yte, p_te)),
        best_iter=int(m.best_iteration), ts_from=str(pd.to_datetime(d.ts.iloc[0], unit="s")),
        ts_to=str(pd.to_datetime(d.ts.iloc[-1], unit="s")),
        split_at=str(pd.to_datetime(d.ts.iloc[cut], unit="s")),
    )
    return d, m, feas, tr, te, Xte, yte, p_te, rep


def thr_table(te: pd.DataFrame, p: np.ndarray) -> pd.DataFrame:
    rows = []
    for th in (0.0, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80):
        m = p >= th
        if th == 0.0:
            m = np.ones(len(p), bool)
        n = int(m.sum())
        if n == 0:
            rows.append(dict(thr=th, n=0, prec=np.nan, ev=np.nan, win=np.nan, lo=np.nan, hi=np.nan))
            continue
        pnl = te.pnl_net.to_numpy()[m]
        ev = float(np.nanmean(pnl))
        se = float(np.nanstd(pnl, ddof=1) / np.sqrt(max(n, 2)))
        rows.append(dict(thr=th, n=n, prec=float(te.label.to_numpy()[m].mean()), ev=ev,
                         win=float((pnl > 0).mean()), lo=ev - 1.96 * se, hi=ev + 1.96 * se,
                         share=n / len(p)))
    return pd.DataFrame(rows)


def run(src: str):
    d, m, feas, tr, te, Xte, yte, p_te, rep = fit(src)
    imp = pd.DataFrame({"feat": feas, "gain": m.feature_importance("gain"),
                        "split": m.feature_importance("split")}).sort_values("gain", ascending=False)
    imp["gain_pct"] = imp.gain / imp.gain.sum()
    tt = thr_table(te, p_te)
    tt_all = thr_table(d, m.predict(d[feas]))
    print(f"\n{'='*104}\n【{src.upper()}】n={rep['n']}  训练 {rep['n_tr']} / 测试 {rep['n_te']}  切分点 {rep['split_at']}")
    print(f"  基率 全 {rep['base']:.1%} / 测试集 {rep['base_te']:.1%} | AUC 训练 {rep['auc_tr']:.3f} / "
          f"测试 {rep['auc_te']:.3f} | 打乱标签对照 AUC {rep['auc_shuffle']:.3f}")
    print(f"  logloss {rep['logloss_te']:.3f}  Brier {rep['brier_te']:.3f}  最佳轮数 {rep['best_iter']}")
    print("\n  特征重要性（gain 占比）：")
    for _, r in imp.head(10).iterrows():
        print(f"    {r.feat:<18} {r.gain_pct:>6.1%}  splits={int(r.split)}")
    print("\n  测试集：概率阈值 → 笔数 / 实际命中率 / 净EV(±95%CI) / 正收益占比")
    for _, r in tt.iterrows():
        if r.n == 0:
            continue
        print(f"    P>={r.thr:.2f}  n={int(r.n):<4} 命中={r.prec:>6.1%}  净EV={r.ev:>+7.4f} "
              f"[{r.lo:>+7.4f},{r.hi:>+7.4f}]  正收益={r.win:>5.1%}  占测试集 {r.share:>5.1%}")
    imp.to_csv(OUT / f"importance_{src}.csv", index=False)
    tt.to_csv(OUT / f"threshold_{src}.csv", index=False)
    tt_all.to_csv(OUT / f"threshold_all_{src}.csv", index=False)
    (OUT / f"meta_{src}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    return dict(src=src, imp=imp, tt=tt, tt_all=tt_all, rep=rep, p_te=p_te, te=te)


if __name__ == "__main__":
    srcs = sys.argv[1:] or ["a2", "zenodo"]
    for s in srcs:
        run(s)
