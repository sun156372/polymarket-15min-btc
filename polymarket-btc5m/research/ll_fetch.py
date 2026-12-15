"""Binance 1s K线拉取（data.binance.vision 日档）→ 本地 parquet。"""
from __future__ import annotations

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data_probe" / ".pylibs"))
try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
except Exception:  # noqa: BLE001
    pass

import pandas as pd  # noqa: E402

OUT = ROOT / "data_source_probe" / "cex"
OUT.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0"}

DAYS = ["2026-08-21", "2026-08-22", "2026-08-23", "2026-08-24"]
frames = []
for d in DAYS:
    url = f"https://data.binance.vision/data/spot/daily/klines/BTCUSDT/1s/BTCUSDT-1s-{d}.zip"
    dst = OUT / f"BTCUSDT-1s-{d}.parquet"
    if dst.exists():
        df = pd.read_parquet(dst)
        print(f"{d} 缓存 {len(df):,} 行")
        frames.append(df)
        continue
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
            raw = r.read()
    except Exception as e:  # noqa: BLE001
        print(f"{d} 下载失败: {e}")
        continue
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        name = z.namelist()[0]
        with z.open(name) as fh:
            df = pd.read_csv(fh, header=None)
    cols = ["open_time", "open", "high", "low", "close", "volume", "close_time",
            "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore"]
    df.columns = cols[: len(df.columns)]
    # 日档时间戳为毫秒；若像微秒（>1e15）则换算
    t = df["open_time"].astype("int64")
    if t.iloc[0] > 10**15:
        t = t // 1000
    df["ts_ms"] = t
    df["ts"] = pd.to_datetime(t, unit="ms", utc=True)
    keep = ["ts", "ts_ms", "open", "high", "low", "close", "volume", "trades", "taker_buy_base"]
    df = df[keep].astype({"open": "float64", "high": "float64", "low": "float64", "close": "float64",
                          "volume": "float64", "taker_buy_base": "float64", "trades": "int64"})
    df.to_parquet(dst, index=False)
    print(f"{d} 下载 {len(df):,} 行  首={df.ts.iloc[0]} 末={df.ts.iloc[-1]}")
    frames.append(df)

all_df = pd.concat(frames, ignore_index=True).drop_duplicates("ts_ms").sort_values("ts_ms")
all_df.to_parquet(OUT / "BTCUSDT_1s_all.parquet", index=False)
print(f"\n合计 {len(all_df):,} 行  {all_df.ts.min()} → {all_df.ts.max()}")
print(f"缺口>2s 的次数: {(all_df.ts_ms.diff() > 2000).sum():,}")
print(all_df.head(3).to_string(index=False))
