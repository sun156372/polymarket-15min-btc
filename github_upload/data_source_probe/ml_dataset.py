"""构建 ML 特征集（两个数据源各一份）。

标签（按用户定义）：触发后「先摸到 +0.20」= 1，「先跌破 -0.10」= 0（相对触发瞬间 mid）。
EV 用 tb_core.simulate 在同一路径上算（吃单、+0.20/-0.10、扣费），与标签口径分开报告。

输出：
  ml/feat_zenodo.parquet  —— 真实 L2（1 秒），含挂单深度/簿变化率等盘口特征
  ml/feat_a2.parquet      —— 成交带（A2），含大单/成交密度等成交特征（A2 盘口表已确认损坏）
"""
from __future__ import annotations

import json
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

import tb_core  # noqa: E402

OUT = ROOT / "data_source_probe" / "ml"
OUT.mkdir(exist_ok=True)
GATE, DROP, TOL, COOL = 180.0, 0.15, 63.0, 60.0
TP_PTS, SL_PTS = 0.20, 0.10


def at(arr: np.ndarray, i: int, default=np.nan):
    return float(arr[i]) if 0 <= i < len(arr) and np.isfinite(arr[i]) else default


def win_at(arr: np.ndarray, t: np.ndarray, t0: float, back: float) -> int:
    """t0-back 秒对应的索引（找不到返回 -1）。"""
    j = int(np.searchsorted(t, t0 - back, side="right")) - 1
    return j if j >= 0 and (t0 - t[j]) <= TOL else -1


def path_label(mid: np.ndarray, i: int, ref: float):
    """先 +0.20 还是先 -0.10；同时返回是否触及过。"""
    up, dn = ref + TP_PTS, ref - SL_PTS
    seg = mid[i:]
    hit_up = np.flatnonzero(seg >= up)
    hit_dn = np.flatnonzero(seg <= dn)
    k_up = int(hit_up[0]) if len(hit_up) else 10**9
    k_dn = int(hit_dn[0]) if len(hit_dn) else 10**9
    return int(k_up < k_dn), int(k_up < 10**9), int(k_dn < 10**9)


def sim_ev(t, bid, ask, i, won, fee_files):
    e = float(ask[i])
    if not np.isfinite(e) or e <= 0:
        return None
    return tb_core.simulate(t, bid, ask, i, bool(won), e, min(e + TP_PTS, 0.99),
                            max(e - SL_PTS, 0.01), mode="taker")


def find_triggers(t, mid, stc):
    out, last = [], -1e9
    for i in range(len(t)):
        if not (GATE < stc[i] <= GATE + 180):
            continue
        if not np.isfinite(mid[i]) or t[i] - last < COOL:
            continue
        j = win_at(mid, t, t[i], 60.0)
        if j < 0 or not np.isfinite(mid[j]) or mid[j] - mid[i] < DROP:
            continue
        out.append((i, j))
        last = t[i]
    return out


# ---------------------------------------------------------------- Zenodo L2
def build_zenodo():
    P = sorted((ROOT / "data_source_probe").rglob("updown_5m.parquet"))[0]
    df = pd.read_parquet(P)
    df["n_bid"] = df["bid_prices"].map(len)
    df["n_ask"] = df["ask_prices"].map(len)
    df["mid"] = (df["best_bid"] + df["best_ask"]) / 2
    df["bd"] = df["bid_sizes"].map(np.sum)
    df["ad"] = df["ask_sizes"].map(np.sum)
    btc = df[(df.coin == "btc") & (df.contract_length == "5m") & (df.n_bid > 0) & (df.n_ask > 0)]
    btc = btc.sort_values(["market_slug", "token_id", "captured_at"]).reset_index(drop=True)

    tok, by_mk = [], {}
    cap_ms = btc.captured_at.astype("int64").to_numpy(float) / 1e6  # captured_at 是 datetime64[us]
    btc = btc.assign(_cap_ms=cap_ms)
    for _, g in btc.groupby(["market_slug", "token_id"], sort=False):
        g = g.reset_index(drop=True)
        k = len(tok)
        tok.append(dict(slug=g.market_slug.iloc[0], token=str(g.token_id.iloc[0]),
                        t=(g.captured_at - g.captured_at.iloc[0]).dt.total_seconds().to_numpy(float),
                        ts_abs=g._cap_ms.to_numpy(float) / 1000.0,
                        bid=g.best_bid.to_numpy(float), ask=g.best_ask.to_numpy(float),
                        mid=g.mid.to_numpy(float), stc=g.seconds_to_close.to_numpy(float),
                        bd=g.bd.to_numpy(float), ad=g.ad.to_numpy(float),
                        nb=g.n_bid.to_numpy(float), na=g.n_ask.to_numpy(float),
                        sp=(g.best_ask - g.best_bid).to_numpy(float),
                        won=g.is_winning_outcome.to_numpy(bool)))
        by_mk.setdefault(g.market_slug.iloc[0], []).append(k)

    rows = []
    for k, x in enumerate(tok):
        for i, j in find_triggers(x["t"], x["mid"], x["stc"]):
            ref = x["mid"][i]
            twin = [q for q in by_mk[x["slug"]] if q != k]
            tc = at(tok[twin[0]]["mid"], i) if twin else np.nan
            j30, j300 = win_at(x["mid"], x["t"], x["t"][i], 30.0), win_at(x["mid"], x["t"], x["t"][i], 300.0)
            seg = x["mid"][max(j30, i - 30):i + 1]
            vol30 = float(np.std(np.diff(seg))) if len(seg) > 2 else np.nan
            seg300 = x["mid"][max(j300, 0):i + 1]
            vol300 = float(np.std(np.diff(seg300))) if len(seg300) > 2 else np.nan
            bd0, ad0 = at(x["bd"], i), at(x["ad"], i)
            depth = bd0 + ad0
            imb = (bd0 - ad0) / depth if depth > 0 else np.nan
            # 簿变化速率：最近 5 秒每秒 |Δdepth|
            k5 = win_at(x["mid"], x["t"], x["t"][i], 5.0)
            if k5 >= 0:
                d5 = np.abs(np.diff(x["bd"][k5:i + 1])) + np.abs(np.diff(x["ad"][k5:i + 1]))
                book_rate = float(np.nanmean(d5) / max(depth, 1e-9)) if len(d5) else np.nan
            else:
                book_rate = np.nan
            base = slice(max(j300, 0), i + 1)
            rows.append(dict(
                source="zenodo", slug=x["slug"], token=x["token"], t=x["t"][i], ts=float(x["ts_abs"][i]),
                stc=float(x["stc"][i]), sec_from_open=300.0 - float(x["stc"][i]),
                mid=ref, spread=at(x["sp"], i),
                spread_base=float(np.nanmedian(x["sp"][base])) if i > 5 else np.nan,
                imb=imb, depth_rel=depth / max(float(np.nanmedian(x["bd"][base] + x["ad"][base])), 1e-9) if i > 5 else np.nan,
                bd=bd0, ad=ad0, nb=at(x["nb"], i), na=at(x["na"], i),
                book_rate=book_rate,
                dump_60s=float(x["mid"][j] - ref), dump_speed=float((x["mid"][j] - ref) / 60.0),
                dump_30s=float(x["mid"][j30] - ref) if j30 >= 0 else np.nan,
                dump_5s=float(x["mid"][k5] - ref) if k5 >= 0 else np.nan,
                decel=float((x["mid"][j] - ref) - (x["mid"][j30] - ref)) if j30 >= 0 else np.nan,
                vol30=vol30, vol300=vol300,
                twin_mid=tc, cross_gap=(ref + tc - 1.0) if np.isfinite(tc) else np.nan,
                twin_imb=(at(tok[twin[0]]["bd"], i) - at(tok[twin[0]]["ad"], i)) /
                         max(at(tok[twin[0]]["bd"], i) + at(tok[twin[0]]["ad"], i), 1e-9) if twin else np.nan,
                won=int(x["won"][i]),
                **dict(zip(("label", "touch_up", "touch_dn"), path_label(x["mid"], i, ref))),
            ))
            tr = sim_ev(x["t"], x["bid"], x["ask"], i, x["won"][i], None)
            rows[-1]["pnl_net"] = tr.pnl_net if tr else np.nan
            rows[-1]["reason"] = tr.reason if tr else "NA"
    d = pd.DataFrame(rows)
    d.to_parquet(OUT / "feat_zenodo.parquet", index=False)
    print(f"[zenodo] 事件 {len(d)} | 正样本率 {d.label.mean():.3f} | 市场 {d.slug.nunique()}")
    print("  列:", ", ".join(c for c in d.columns if c not in ("source", "slug", "token")))
    print(f"  EV(吃单+0.20/-0.10) 均值 {np.nanmean(d.pnl_net):+.4f} | TP/SL 占比 "
          f"{(d.reason=='TP').mean():.1%}/{(d.reason=='SL').mean():.1%}")
    return d


# ---------------------------------------------------------------- A2 成交带
def build_a2():
    files = sorted((ROOT / "data_source_probe" / "a2" / "trades").glob("*.parquet"))
    rows = []
    for p in files:
        d = pd.read_parquet(p)
        d = d[(d.asset.astype(str).str.upper() == "BTC") & d.market_id.str.contains("-updown-5m-", na=False)]
        if d.empty:
            continue
        d["start_ms"] = d.market_id.str.rsplit("-", n=1).str[-1].astype("int64") * 1000
        d["ts_ms"] = d.timestamp.astype("datetime64[ms]").astype("int64")
        d = d.sort_values(["market_id", "token_id", "ts_ms"])
        d["is_sell"] = (d.side.astype(str).str.upper() == "SELL").astype(float)
        for (mk, tk), g in d.groupby(["market_id", "token_id"], sort=False):
            g = g.reset_index(drop=True)
            t = (g.ts_ms - g.ts_ms.iloc[0]).to_numpy(float) / 1000.0
            px = g.price.to_numpy(float)
            sz = g["size"].to_numpy(float)
            sl = g.is_sell.to_numpy(float)
            stc = (g.start_ms.iloc[0] + 300_000 - g.ts_ms.to_numpy(float)) / 1000.0
            hrs = ((g.ts_ms.to_numpy(float) // 3_600_000) % 24)
            keep = (stc >= -5) & (stc <= 320)
            if keep.sum() < 20:
                continue
            t, px, sz, stc, sl = t[keep], px[keep], sz[keep], stc[keep], sl[keep]
            hrs = hrs[keep]
            won = bool(px[-1] > 0.5) if abs(px[-1] - 0.5) > 0.25 else None
            if won is None and abs(px[int(np.argmin(np.abs(stc)))] - 0.5) > 0.25:
                won = bool(px[int(np.argmin(np.abs(stc)))] > 0.5)
            if won is None:
                continue
            bid, ask = px - 0.01, px + 0.01
            tsabs = g.ts_ms.to_numpy(float) / 1000.0
            for i, j in find_triggers(t, px, stc):
                ref = float(px[i])
                k30 = win_at(px, t, t[i], 30.0)
                k5 = win_at(px, t, t[i], 5.0)
                seg = slice(max(j, 0), i + 1)
                s30 = slice(max(k30, 0), i + 1)
                n60 = sz[seg].size
                vol30 = float(np.std(np.diff(px[max(j, 0):i + 1]))) if i - max(j, 0) > 2 else np.nan
                med = float(np.median(sz[seg])) if n60 else np.nan
                rows.append(dict(
                    source="a2", slug=str(mk), token=str(tk), t=float(t[i]), ts=float(tsabs[i]),
                    stc=float(stc[i]), sec_from_open=300.0 - float(stc[i]), mid=ref,
                    spread=0.02, spread_base=0.02,
                    dump_60s=float(px[j] - ref), dump_speed=float((px[j] - ref) / 60.0),
                    dump_30s=float(px[k30] - ref) if k30 >= 0 else np.nan,
                    dump_5s=float(px[k5] - ref) if k5 >= 0 else np.nan,
                    decel=float((px[j] - ref) - (px[k30] - ref)) if k30 >= 0 else np.nan,
                    vol30=vol30, vol300=np.nan,
                    n_tr_60s=float(n60),
                    avg_size_60s=float(sz[seg].mean()) if n60 else np.nan,
                    med_size_60s=med,
                    big_share_60s=float((sz[seg] > 5 * med).mean()) if n60 and med else np.nan,
                    n_tr_5s=float(sz[max(k5, 0):i + 1].size) if k5 >= 0 else np.nan,
                    rate_ratio=float((sz[max(k5, 0):i + 1].size / 5.0) / (n60 / 60.0)) if k5 >= 0 and n60 > 4 else np.nan,
                    sell_ratio_60s=float(sl[seg].mean()) if n60 else np.nan,
                    sell_ratio_5s=float(sl[max(k5, 0):i + 1].mean()) if k5 >= 0 else np.nan,
                    avg_size_5s=float(sz[max(k5, 0):i + 1].mean()) if k5 >= 0 else np.nan,
                    hour_utc=float(hrs[i]),
                    won=int(won),
                    **dict(zip(("label", "touch_up", "touch_dn"), path_label(px, i, ref))),
                ))
                tr = sim_ev(t, bid, ask, i, won, None)
                rows[-1]["pnl_net"] = tr.pnl_net if tr else np.nan
                rows[-1]["reason"] = tr.reason if tr else "NA"
    d = pd.DataFrame(rows)
    d.to_parquet(OUT / "feat_a2.parquet", index=False)
    print(f"[a2] 事件 {len(d)} | 正样本率 {d.label.mean():.3f} | 市场 {d.slug.nunique()} | 日期跨度 {d.hour_utc.size}")
    print(f"  EV(吃单+0.20/-0.10) 均值 {np.nanmean(d.pnl_net):+.4f} | TP/SL 占比 "
          f"{(d.reason=='TP').mean():.1%}/{(d.reason=='SL').mean():.1%}")
    return d


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    if which in ("both", "zenodo"):
        build_zenodo()
    if which in ("both", "a2"):
        build_a2()
