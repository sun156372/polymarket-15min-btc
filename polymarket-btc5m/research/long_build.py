"""15m / 4h：Binance 1 秒参考价（逐市场，严格因果）+ 0~180 秒稠密面板 + 21 个特征。

参考价对齐：第 t 秒只用「t-1 秒已收盘」的 close，绝不使用本秒内部未来价。
"""
from __future__ import annotations

import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data_probe" / ".pylibs"))
try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
except Exception:  # noqa: BLE001
    pass

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DS = ROOT / "data_source_probe"
ZEN = DS / "zen"
BASE = "https://data-api.binance.vision"
SYM = {"btc": "BTCUSDT", "eth": "ETHUSDT", "sol": "SOLUSDT", "xrp": "XRPUSDT",
       "doge": "DOGEUSDT", "bnb": "BNBUSDT", "hype": "HYPEUSDT", "zec": "ZECUSDT"}
LOOKBACK, HORIZON = 60, 300   # 观测 300 秒，但入场只允许 sfo < 180


def get(url: str, tries: int = 4):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read())
        except Exception:  # noqa: BLE001
            if k == tries - 1:
                raise
    return None


def fetch_ref(sym: str, t0_ms: int, t1_ms: int) -> pd.DataFrame:
    out, start = [], t0_ms
    while start < t1_ms:
        rows = get(f"{BASE}/api/v3/klines?symbol={sym}&interval=1s&startTime={start}&endTime={t1_ms}&limit=1000")
        if not rows:
            break
        out.extend(rows)
        start = rows[-1][0] + 1000
        if len(rows) < 1000:
            break
    if not out:
        return pd.DataFrame(columns=["sec", "close"])
    d = pd.DataFrame(out, columns=["ms", "o", "h", "l", "close", "v", "ms2", "qv", "n", "tb", "tq", "ig"])
    d["sec"] = d["ms"].astype("int64") // 1000
    d["close"] = d["close"].astype(float)
    return d[["sec", "close"]].drop_duplicates("sec").sort_values("sec")


def as_list(v):
    if v is None:
        return []
    if isinstance(v, str):
        try:
            v = json.loads(v or "[]")
        except Exception:  # noqa: BLE001
            return []
    if hasattr(v, "tolist"):
        v = v.tolist()
    if isinstance(v, dict):
        return [float(x) for x in v.values()]
    if isinstance(v, (list, tuple)):
        if v and isinstance(v[0], (list, tuple, dict)):
            return []
        return [float(x) for x in v]
    return [float(v)]


def load(length: str) -> pd.DataFrame:
    d = pd.read_parquet(ZEN / f"updown_{length}.parquet")
    d = d[d["coin"].isin(SYM)].copy()
    up = d[d["outcome"].astype(str).str.lower().str.startswith("up")].copy()
    if up.empty:
        up = d.sort_values(["market_slug", "token_id"]).groupby("market_slug").head(1).copy()
    up["start_ms"] = up["market_slug"].str.rsplit("-", n=1).str[-1].astype("int64") * 1000
    up["sec"] = (up["captured_at"] - pd.Timestamp(0, tz="UTC")).dt.total_seconds().astype("int64")
    up["end_s"] = (up["market_end_at"] - pd.Timestamp(0, tz="UTC")).dt.total_seconds().astype("int64")
    up["best_bid"] = pd.to_numeric(up["best_bid"], errors="coerce")
    up["best_ask"] = pd.to_numeric(up["best_ask"], errors="coerce")
    up["bid"] = up["bid_prices"].map(as_list)
    up["bs"] = up["bid_sizes"].map(as_list)
    up["ask"] = up["ask_prices"].map(as_list)
    up["asz"] = up["ask_sizes"].map(as_list)
    up["bid_depth"] = up["bs"].map(lambda x: float(np.sum(x)) if len(x) else np.nan)
    up["ask_depth"] = up["asz"].map(lambda x: float(np.sum(x)) if len(x) else np.nan)
    up["n_bid"] = up["bid"].map(len)
    up["n_ask"] = up["ask"].map(len)
    return up


def build(length: str, up: pd.DataFrame) -> pd.DataFrame:
    cache = ZEN / f"refs_{length}.parquet"
    if cache.exists():
        refs = pd.read_parquet(cache)
        print(f"  参考价缓存 {len(refs):,} 行")
    else:
        jobs = [(s, SYM[g["coin"].iloc[0]], int(g["start_ms"].iloc[0])) for s, g in up.groupby("market_slug")]

        def work(j):
            slug, sym, s_ms = j
            rf = fetch_ref(sym, s_ms - LOOKBACK * 1000, s_ms + (HORIZON + 2) * 1000)
            rf["market"] = slug
            return rf

        with ThreadPoolExecutor(max_workers=8) as ex:
            refs = pd.concat(list(ex.map(work, jobs)), ignore_index=True)
        refs.to_parquet(cache, index=False)
        print(f"  参考价下载 {len(refs):,} 行 / {refs.market.nunique()} 市场")

    out = []
    for slug, g in up.groupby("market_slug", sort=False):
        g = g.sort_values("sec").drop_duplicates("sec").reset_index(drop=True)
        if g.empty:
            continue
        s = int(g["start_ms"].iloc[0]) // 1000
        rf = refs[refs["market"] == slug]
        if rf.empty:
            continue
        ref = rf.set_index("sec")["close"].sort_index()
        # 因果：第 t 秒用 t-1 的已收盘 close
        ref = ref.shift(1)
        sfo = (g["sec"] - s).to_numpy()
        keep = (sfo >= 0) & (sfo < HORIZON)
        if not keep.any():
            continue
        g = g[keep].reset_index(drop=True)
        sfo = sfo[keep]
        f = pd.DataFrame({
            "sfo": sfo, "sec": g["sec"].to_numpy(),
            "mid": ((g["best_bid"] + g["best_ask"]) / 2).to_numpy(),
            "bid": g["best_bid"].to_numpy(), "ask": g["best_ask"].to_numpy(),
            "bid_depth": g["bid_depth"].to_numpy(), "ask_depth": g["ask_depth"].to_numpy(),
            "n_bid": g["n_bid"].to_numpy(), "n_ask": g["n_ask"].to_numpy(),
        }).set_index("sfo")
        f = f[~f.index.duplicated()].reindex(range(HORIZON))
        f[["mid", "bid", "ask", "bid_depth", "ask_depth", "n_bid", "n_ask"]] = \
            f[["mid", "bid", "ask", "bid_depth", "ask_depth", "n_bid", "n_ask"]].ffill(limit=5)
        f["ref"] = ref.reindex(f.index + s).to_numpy()
        f["ref"] = f["ref"].ffill(limit=5)
        f["sfo"] = f.index.to_numpy().astype("int64")
        rows = refs[refs["market"] == slug]
        before = rows[rows["sec"] < s]
        r_open = float(before["close"].iloc[-1]) if len(before) else np.nan
        f["ref_open"] = r_open
        f["market"] = slug
        f["coin"] = g["coin"].iloc[0]
        f["length"] = length
        f["stc"] = int(g["end_s"].iloc[0]) - (f.index + s)
        out.append(f.reset_index(drop=True))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def features(p: pd.DataFrame) -> pd.DataFrame:
    out = []
    for mid, g in p.groupby("market", sort=False):
        g = g.reset_index(drop=True)
        base = g["ref"] / g["ref_open"] - 1
        r = {"sfo": g["sfo"], "stc": g["stc"], "mid": g["mid"], "bid": g["bid"], "ask": g["ask"]}
        r["spread"] = g["ask"] - g["bid"]
        r["spread_ticks"] = (r["spread"] / 0.01).round().clip(0, 50)
        r["obi"] = (g["bid_depth"] - g["ask_depth"]) / (g["bid_depth"] + g["ask_depth"] + 1e-9)
        r["bid_depth"] = np.log1p(g["bid_depth"]); r["ask_depth"] = np.log1p(g["ask_depth"])
        r["n_bid"] = g["n_bid"]; r["n_ask"] = g["n_ask"]
        r["ref_dd_open"] = base
        for w in (3, 5, 10, 30, 60, 180):
            r[f"ref_ret_{w}"] = base - base.shift(w)
        r["ref_amp_5"] = base.rolling(5).max() - base.rolling(5).min()
        r["ref_zero_5"] = (base.diff().abs() < 1e-12).rolling(5).sum()
        r["mid_chg_5"] = g["mid"] - g["mid"].shift(5)
        r["mid_chg_10"] = g["mid"] - g["mid"].shift(10)
        r["mom_div"] = r["ref_ret_5"] - r["ref_ret_60"]
        r["stall_div"] = r["ref_ret_10"] - r["ref_ret_60"]
        r["fwd60"] = g["mid"].shift(-60) - g["mid"]
        r["y"] = (r["fwd60"] > 0).astype(float).where(r["fwd60"].notna())
        t = pd.DataFrame(r)
        t["market"] = mid; t["coin"] = g["coin"].iloc[0]; t["length"] = g["length"].iloc[0]
        out.append(t)
    f = pd.concat(out, ignore_index=True)
    return f


if __name__ == "__main__":
    for length in ("15m", "4h"):
        print(f"===== {length}")
        up = load(length)
        print(f"  市场 {up['market_slug'].nunique()} | 币种 {sorted(up['coin'].unique())}")
        p = build(length, up)
        if p.empty:
            print("  空"); continue
        print(f"  稠密面板 {len(p):,} 行 / {p.market.nunique()} 市场 | mid 缺失 {p.mid.isna().mean():.1%} | ref 缺失 {p.ref.isna().mean():.1%}")
        f = features(p)
        f = f[f["y"].notna() & f["ref_ret_60"].notna() & f["mid"].notna()]
        f.to_parquet(ZEN / f"panel_{length}_feat.parquet", index=False)
        print(f"  可用 {len(f):,} 行 / {f.market.nunique()} 市场 | 正样本 {f.y.mean():.1%}")
        print(f"  mid 中位 {f.mid.median():.3f} | spread 中位 {f.spread.median():.3f} | 深度中位 {f.bid_depth.median():.2f}")
