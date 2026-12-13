"""开盘 0~90 秒：L2 特征 + 现货 ROC + 停滞 + 多尺度动量 → LightGBM 概率 → 凯莉 + 动态出场。"""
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

DS = ROOT / "data_source_probe"
FEE_RATE = 0.07
TICK = 0.01

p = pd.read_parquet(DS / "zen" / "panel_raw.parquet").sort_values(["market", "sec"]).reset_index(drop=True)
print(f"面板 {len(p):,} 行 / {p.market.nunique()} 市场")

# ---------- 现货序列（Binance 1 秒）----------
b = pd.read_parquet(DS / "cex" / "BTCUSDT_1s_all.parquet")
b["sec"] = pd.to_datetime(b["ts"], utc=True).dt.tz_convert("UTC").dt.tz_localize(None).astype("datetime64[s]").astype("int64")
b = b.sort_values("sec").drop_duplicates("sec")
bs = b.set_index("sec")["close"].to_numpy(float)
b0 = int(b["sec"].iloc[0])

feats = []
for mid, g in p.groupby("market", sort=False):
    g = g.sort_values("sec").reset_index(drop=True)
    sec = g["sec"].to_numpy("int64")
    slot = sec - b0
    sfo = g["sec_from_open"].to_numpy(int)
    stc = g["stc"].to_numpy(float)
    bid, ask, mid_px = g["bid"].to_numpy(float), g["ask"].to_numpy(float), g["mid"].to_numpy(float)
    spread = ask - bid
    bd, ad = g["bid_depth"].to_numpy(float), g["ask_depth"].to_numpy(float)
    nbd, nad = g["n_bid"].to_numpy(float), g["n_ask"].to_numpy(float)

    ref = bs[slot]
    ref_open = ref[0]
    def ret_back(k):
        out = np.full(len(slot), np.nan)
        ok = slot - k >= 0
        out[ok] = ref[ok] / bs[slot[ok] - k] - 1.0
        return out

    r3, r5, r10, r30, r60 = (ret_back(k) for k in (3, 5, 10, 30, 60))
    # 赔率本身的 5s / 10s 变化：按秒回溯
    def mid_back(k):
        pos = np.searchsorted(sec, sec - k, side="right") - 1
        out = np.full(len(sec), np.nan)
        ok = (pos >= 0) & (sec[pos] <= sec - k)
        out[ok] = mid_px[pos[ok]]
        return out

    m5 = mid_px / mid_back(5) - 1
    m10 = mid_px / mid_back(10) - 1
    # 停滞：最近 5 秒现货振幅 / 均值，以及零变动 tick 数
    amp = np.full(len(ref), np.nan)
    zero = np.full(len(ref), np.nan)
    for i, s in enumerate(slot):
        lo = max(0, s - 4)
        seg = bs[lo:s + 1]
        if len(seg) >= 3:
            amp[i] = (seg.max() - seg.min()) / seg.mean()
            zero[i] = float((np.diff(seg) == 0).sum()) / (len(seg) - 1)

    f = pd.DataFrame({
        "market": mid, "sec": sec, "sfo": sfo, "stc": stc,
        "bid": bid, "ask": ask, "mid": mid_px, "spread": spread,
        "bid_depth": bd, "ask_depth": ad, "n_bid": nbd, "n_ask": nad,
        "obi": (bd - ad) / np.maximum(bd + ad, 1e-9),
        "ref_ret_3": r3, "ref_ret_5": r5, "ref_ret_10": r10, "ref_ret_30": r30, "ref_ret_60": r60,
        "ref_dd_open": ref / ref_open - 1,
        "ref_amp_5": amp, "ref_zero_5": zero,
        "mid_chg_5": m5, "mid_chg_10": m10,
        "mom_div": r5 - r60,
        "stall_div": amp * -1e3,
        "spread_ticks": spread / TICK,
        "win": bool(g["win"].iloc[0]),
    })
    feats.append(f)
F = pd.concat(feats, ignore_index=True)

# ---------- 标签：未来 60 秒 mid 是否上涨 ----------
F["y"] = np.nan
F["fwd60"] = np.nan
for mid, g in F.groupby("market", sort=False):
    idx = g.index.to_numpy()
    sec = g["sec"].to_numpy("int64")
    mp = g["mid"].to_numpy(float)
    pos = np.searchsorted(sec, sec + 60, side="left")
    ok = (pos < len(sec)) & (sec[pos - 1] == sec) if len(sec) else np.zeros(0, bool)
    ok = pos < len(sec)
    tg = np.where(ok, mp[np.minimum(pos, len(sec) - 1)], np.nan)
    F.loc[idx, "fwd60"] = tg - mp
    F.loc[idx, "y"] = (tg > mp).astype(float)
F.loc[F["fwd60"].isna(), "y"] = np.nan

FEATS = ["sfo", "stc", "mid", "spread", "obi", "bid_depth", "ask_depth", "n_bid", "n_ask",
         "ref_ret_3", "ref_ret_5", "ref_ret_10", "ref_ret_30", "ref_ret_60", "ref_dd_open",
         "ref_amp_5", "ref_zero_5", "mid_chg_5", "mid_chg_10", "mom_div", "stall_div"]

d = F[F["sfo"] <= 90].dropna(subset=["y", "ref_ret_60", "ref_amp_5", "obi"]).copy()
d = d[d["mid"].between(0.03, 0.97)]
print(f"开盘 0~90 秒可用样本 {len(d):,} 行 / {d.market.nunique()} 市场 | 正样本率 {d['y'].mean():.3f}")

# ---------- 分市场 5 折（组外验证）----------
mkts = sorted(d["market"].unique())
rng = np.random.default_rng(7)
order = rng.permutation(len(mkts))
fold_of = {mkts[order[i]]: i % 5 for i in range(len(mkts))}
d["fold"] = d["market"].map(fold_of)

oof = pd.Series(np.nan, index=d.index)
imps = []
aucs = []
for f in range(5):
    tr = d[d["fold"] != f]
    te = d[d["fold"] == f]
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15,
                           min_child_samples=30, subsample=0.8, colsample_bytree=0.8,
                           reg_lambda=1.0, random_state=7, verbose=-1)
    m.fit(tr[FEATS], tr["y"])
    pr = m.predict_proba(te[FEATS])[:, 1]
    oof.loc[te.index] = pr
    if te["y"].nunique() > 1:
        aucs.append(roc_auc_score(te["y"], pr))
    imps.append(pd.Series(m.feature_importances_, index=FEATS))
print(f"AUC（组外，5 折）: {np.mean(aucs):.4f} ± {np.std(aucs):.4f}  各折 {[round(a,3) for a in aucs]}")
imp = pd.concat(imps, axis=1).mean(axis=1).sort_values(ascending=False)
imp_pct = imp / imp.sum() * 100
print("\n特征重要性（gain 占比）Top10:")
print(imp_pct.head(10).round(1).to_string())

d["P"] = oof
d = d.dropna(subset=["P"])

# ---------- 逐市场模拟 ----------
def run(policy, pmin=0.30, kelly_cap=0.25, exit_p=0.40, R=0.05, m=1.5):
    bank, peak, mdd = 1.0, 1.0, 0.0
    trades = []
    for mid, g in d.groupby("market", sort=False):
        g = g.sort_values("sec").reset_index(drop=True)
        sec = g["sec"].to_numpy(); ask = g["ask"].to_numpy(); bid = g["bid"].to_numpy()
        P = g["P"].to_numpy(); stc = g["stc"].to_numpy(); mp = g["mid"].to_numpy()
        i = 0
        while i < len(g):
            if P[i] < pmin or ask[i] >= 0.98:
                i += 1
                continue
            q = ask[i]
            edge = P[i] - q
            if edge <= 0.02:
                i += 1
                continue
            f = max(0.0, min(kelly_cap, edge / (1 - q)))
            if policy == "fixed":
                f = 1.0
                tp, sl = q + m * R, q - R
                j, exitp, reason = i + 1, None, "time"
                while j < len(g):
                    if stc[j] <= 30:
                        exitp, reason = bid[j], "time"
                        break
                    if bid[j] >= tp:
                        exitp, reason = tp, "tp"
                        break
                    if bid[j] <= sl:
                        exitp, reason = sl, "sl"
                        break
                    j += 1
                if exitp is None:
                    exitp, reason = bid[min(j, len(g) - 1)], "end"
            else:
                j, exitp, reason = i + 1, None, "time"
                while j < len(g):
                    if stc[j] <= 30 or P[j] < exit_p:
                        exitp, reason = bid[j], ("time" if stc[j] <= 30 else "signal")
                        break
                    j += 1
                if exitp is None:
                    exitp, reason = bid[min(j, len(g) - 1)], "end"
            gross = (exitp - q) * f / q
            fee = FEE_RATE * q * (1 - q) * f / q
            ret = gross - fee
            bank *= (1 + ret)
            peak = max(peak, bank)
            mdd = min(mdd, bank / peak - 1)
            trades.append({"market": mid, "entry": q, "exit": exitp, "f": f,
                           "ret": ret, "reason": reason, "P": P[i], "stc": stc[i]})
            i = j + 1 if j > i else i + 1
    t = pd.DataFrame(trades)
    if t.empty:
        return t, bank, mdd
    return t, bank, mdd


for name, pol in (("固定 1.5:1（全仓）", "fixed"), ("凯莉 + 动态出场", "kelly")):
    t, bank, mdd = run(pol)
    if t.empty:
        print(f"\n{name}: 无成交")
        continue
    win = (t["ret"] > 0).mean()
    print(f"\n{name}: 成交 {len(t)} 笔 | 胜率 {win:.1%} | 净 EV/笔 {t['ret'].mean():+.4f} "
          f"| 期末本金 {bank:.4f}x | 最大回撤 {mdd:.2%} | 平均出场原因 {t['reason'].value_counts().to_dict()}")

d.to_parquet(DS / "zen" / "panel_model.parquet", index=False)
imp_pct.to_csv(DS / "zen" / "importance.csv", header=["pct"])
print("\n保存 → zen/panel_model.parquet, zen/importance.csv")
