"""A2 逐笔成交（trade tape）→ BTC 5m 每秒聚合 + 微观特征面板。

tape 字段：timestamp(us) / asset / market_id / token_id / side(主动方向) / price / size / maker
输出：zen/tape_btc5m_1s.parquet（每 token 每秒）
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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

TR = ROOT / "data_source_probe" / "a2" / "trades"
OUT = ROOT / "data_source_probe" / "zen"
COLS = ["timestamp", "asset", "market_id", "token_id", "side", "price", "size", "maker"]


def one_day(p: Path) -> pd.DataFrame:
    d = pq.read_table(p, columns=COLS).to_pandas()
    d = d[d["asset"] == "BTC"]
    d = d[d["market_id"].str.contains("updown-5m", regex=False)]
    if d.empty:
        return pd.DataFrame()
    d["sec"] = d["timestamp"].astype("datetime64[us]").astype("int64") // 1_000_000
    d["is_buy"] = (d["side"].str.upper() == "BUY")
    d["amt"] = d["price"] * d["size"]
    g = d.groupby(["market_id", "token_id", "sec"], sort=True)
    out = pd.DataFrame({
        "px": g["price"].last(),
        "vb": g.apply(lambda x: x.loc[x["is_buy"], "size"].sum()),
        "vs": g.apply(lambda x: x.loc[~x["is_buy"], "size"].sum()),
        "nb": g["is_buy"].sum(),
        "ns": g.apply(lambda x: (~x["is_buy"]).sum()),
        "n": g.size(),
        "amt": g["amt"].sum(),
        "max_sz": g["size"].max(),
        "n_maker": g["maker"].nunique(),
    }).reset_index()
    out["ns"] = out["n"] - out["nb"]
    out["day"] = p.stem
    return out


if __name__ == "__main__":
    files = sorted(TR.glob("*.parquet"))
    print(f"{len(files)} 天 tape")
    parts = []
    for i, p in enumerate(files, 1):
        t = one_day(p)
        if not t.empty:
            parts.append(t)
        if i % 4 == 0:
            print(f"  {i}/{len(files)} 天，累计 {sum(len(x) for x in parts):,} 行")
    d = pd.concat(parts, ignore_index=True)
    d["start"] = d["market_id"].str.rsplit("-", n=1).str[-1].astype("int64")
    d["sfo"] = d["sec"] - d["start"]
    d = d[(d["sfo"] >= 0) & (d["sfo"] < 300)].reset_index(drop=True)
    d.to_parquet(OUT / "tape_btc5m_1s.parquet", index=False)
    print(f"保存 {len(d):,} 行 | {d.market_id.nunique()} 市场 | {d.token_id.nunique()} token | "
          f"天 {d.day.nunique()} | 时间 {d.sec.min()} → {d.sec.max()}")
