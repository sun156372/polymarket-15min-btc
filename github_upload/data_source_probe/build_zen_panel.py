"""Zenodo 1 秒 L2（真正的盘口）+ Binance 1 秒 K 线（现货参考价）→ 开盘 0~90 秒的高精度面板。"""
from __future__ import annotations

import json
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

DS = ROOT / "data_source_probe"
z = pd.read_parquet(DS / "cache" / "updown_5m.parquet")
z = z[z["coin"] == "btc"].copy()
print(f"Zenodo BTC 5m: {len(z):,} 行 / {z.market_slug.nunique()} 市场 / "
      f"{z.captured_at.min()} → {z.captured_at.max()}")
print("  每市场快照数 中位:", z.groupby("market_slug").size().median())
print("  outcome 取值:", z["outcome"].unique().tolist(), "| winner 取值:", z["winner"].unique().tolist())

b = pd.read_parquet(DS / "cex" / "BTCUSDT_1s_all.parquet")
print(f"\nBinance 1s: {len(b):,} 行 / {b.ts.min()} → {b.ts.max()}")


def parse_levels(s):
    if isinstance(s, str):
        try:
            return np.asarray(json.loads(s), dtype=float)
        except Exception:  # noqa: BLE001
            return np.asarray([], dtype=float)
    if s is None:
        return np.asarray([], dtype=float)
    try:
        return np.asarray(list(s), dtype=float)
    except Exception:  # noqa: BLE001
        return np.asarray([], dtype=float)


up = z[z["outcome"] == "Up"].copy()
up["t"] = pd.to_datetime(up["captured_at"], utc=True).dt.tz_convert("UTC").dt.tz_localize(None)
up = up.sort_values(["market_slug", "t"])
print(f"\nUp 侧快照 {len(up):,} 行")
print("  best_bid/best_ask 缺失:", up["best_bid"].isna().sum(), up["best_ask"].isna().sum())
print("  价位数组样本:", up["bid_prices"].iloc[0][:120])

rows = []
for slug, g in up.groupby("market_slug", sort=False):
    g = g.sort_values("t")
    t = g["t"].to_numpy("datetime64[s]")
    end_ms = int(pd.Timestamp(g["market_end_at"].iloc[0]).timestamp() * 1000)
    bb = pd.to_numeric(g["best_bid"], errors="coerce").to_numpy(float)
    ba = pd.to_numeric(g["best_ask"], errors="coerce").to_numpy(float)
    win = bool(g["is_winning_outcome"].iloc[0])
    mid = (bb + ba) / 2
    spread = ba - bb
    bd = np.array([float(s.sum()) if s.size else 0.0 for s in map(parse_levels, g["bid_sizes"])])
    ad = np.array([float(s.sum()) if s.size else 0.0 for s in map(parse_levels, g["ask_sizes"])])
    nb = np.array([s.size for s in map(parse_levels, g["bid_sizes"])])
    na = np.array([s.size for s in map(parse_levels, g["ask_sizes"])])
    sec = t.astype("datetime64[s]").astype("int64")
    rows.append(pd.DataFrame({
        "market": slug, "sec": sec, "end_ms": end_ms, "win": win,
        "bid": bb, "ask": ba, "mid": mid, "spread": spread,
        "bid_depth": bd, "ask_depth": ad, "n_bid": nb, "n_ask": na,
    }))
p = pd.concat(rows, ignore_index=True)
print(f"合并后 {len(p):,} 行 / {p.market.nunique()} 市场")

# Binance 对齐：只用「已经收盘」的那一秒，绝不用未来
b["sec"] = pd.to_datetime(b["ts"], utc=True).dt.tz_convert("UTC").dt.tz_localize(None).astype("datetime64[s]").astype("int64")
b = b.sort_values("sec").set_index("sec")["close"]
p = p.sort_values(["market", "sec"])
p["ref"] = p["sec"].map(b)
miss = p["ref"].isna().mean()
print(f"参考价缺失率 {miss:.1%}（Binance 覆盖 2026-08-21~24，Zenodo 同期）")

p = p.dropna(subset=["ref", "mid"])
p = p[(p["ask"] > 0) & (p["ask"] < 1) & (p["bid"] > 0) & (p["bid"] < 1)]
p = p[p["spread"] >= 0]
print(f"有效 {len(p):,} 行")

# 只保留每个市场开盘 0~90 秒（用市场结束时间倒推不现实，用组内首个快照近似开盘）
p["k"] = p.groupby("market").cumcount()
p["sec_from_open"] = (p["sec"] - p.groupby("market")["sec"].transform("min")).astype(int)
print(f"开盘 0~90 秒内 {len(p[p['sec_from_open'] <= 90]):,} 行")

p["stc"] = p["end_ms"] / 1000.0 - p["sec"]
p.to_parquet(DS / "zen" / "panel_raw.parquet", index=False)
print("保存 →", DS / "zen" / "panel_raw.parquet")
print(p.groupby("market")["sec_from_open"].max().describe().to_string())
