"""把 A2 成交 tape 聚合成「每秒最后成交价」，只保留 BTC 5m 市场。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data_probe" / ".pylibs"))
try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
except Exception:  # noqa: BLE001
    pass

import pandas as pd  # noqa: E402

DS = ROOT / "data_source_probe"
SRC = DS / "a2" / "trades"
OUT = DS / "a2" / "trades_1s"
OUT.mkdir(parents=True, exist_ok=True)

days = sorted(p.stem for p in SRC.glob("*.parquet"))
print("可用交易日:", days)
tot = 0
for d in days:
    dst = OUT / f"{d}.parquet"
    if dst.exists():
        n = pd.read_parquet(dst, columns=["sec"]).shape[0]
        print(f"{d} 已存在 {n:,} 行")
        tot += n
        continue
    df = pd.read_parquet(SRC / f"{d}.parquet")
    df = df[df["market_id"].str.contains("btc-updown-5m", na=False)].copy()
    if df.empty:
        print(f"{d} 无 BTC 5m 成交")
        continue
    df["ts"] = pd.to_datetime(df["timestamp"], utc=True)
    df["sec"] = df["ts"].dt.tz_convert("UTC").dt.tz_localize(None).astype("datetime64[s]").astype("int64")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["size"] = pd.to_numeric(df["size"], errors="coerce")
    g = (df.sort_values("ts")
           .groupby(["market_id", "token_id", "sec"], as_index=False)
           .agg(price=("price", "last"), volume=("size", "sum"), n_trades=("size", "size")))
    g.to_parquet(dst, index=False)
    print(f"{d}: 原始 {len(df):,} 笔 → 秒级 {len(g):,} 行 / {g.market_id.nunique()} 市场")
    tot += len(g)
print(f"\n合计秒级行数 {tot:,}")
