"""A2（成交带）构建 + 三重障碍扫描。

为什么用 trades 而不是 orderbooks：A2 的 orderbook 表把档位从「便宜端」截断了
（bid 取 0.01..0.10、ask 取 0.90..0.99），best_bid/best_ask 恒为 0.10/0.90，mid 被钉在 0.50，
20 天里没有一行 spread<=0.10 —— 无法做任何按价位的路径模拟。成交带是唯一可用的价格路径。

摩擦：成交价 px 视为「公允价」，买用 px+h、卖用 px-h（h=0.01 半个最小跳动），h 可调。
结算方向：到期前最后 30s 内最后一笔成交价 >0.5 判赢（并要求 |px-0.5|>0.25）。
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data_probe" / ".pylibs"))
try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
except Exception:  # noqa: BLE001
    pass

import numpy as np
import pandas as pd

A2 = ROOT / "data_source_probe" / "a2"
files = sorted((A2 / "trades").glob("*.parquet"))
print(f"成交带日文件 {len(files)} 个")

first = pd.read_parquet(files[0])
print("列:", list(first.columns), "| rows", len(first))
print(first.head(3).to_string()[:400])

px_col = next(c for c in ("price", "trade_price", "px") if c in first.columns)
frames = []
for p in files:
    d = pd.read_parquet(p, columns=["timestamp", "asset", "market_id", "token_id", px_col])
    d = d[(d.asset.astype(str).str.upper() == "BTC") & (d.market_id.str.contains("-updown-5m-", na=False))]
    frames.append(d)
raw = pd.concat(frames, ignore_index=True)
print(f"\nBTC 5m 成交 {len(raw):,} 笔 / 市场 {raw.market_id.nunique():,}")

raw["start_ms"] = raw.market_id.str.rsplit("-", n=1).str[-1].astype("int64") * 1000
raw["ts_ms"] = raw.timestamp.astype("datetime64[ms]").astype("int64")
raw["stc"] = (raw.start_ms + 300_000 - raw.ts_ms) / 1000.0
raw = raw[(raw.stc >= -5) & (raw.stc <= 320)]
raw = raw.sort_values(["market_id", "token_id", "ts_ms"])
print(f"裁剪后 {len(raw):,} 笔 | 每市场 token 数 {raw.groupby('market_id').token_id.nunique().value_counts().to_dict()}")

tokens, bad = [], 0
for (mkt, tok), g in raw.groupby(["market_id", "token_id"], sort=False):
    g = g.reset_index(drop=True)
    stc = g.stc.to_numpy(float)
    px = g[px_col].to_numpy(float)
    k = int(np.argmin(np.abs(stc)))
    if abs(stc[k]) > 30 or not np.isfinite(px[k]) or abs(px[k] - 0.5) < 0.25:
        won, bad = None, bad + 1
    else:
        won = bool(px[k] > 0.5)
    tokens.append(dict(market=str(mkt), token=str(tok),
                       t=(g.ts_ms - g.ts_ms.iloc[0]).to_numpy(float) / 1000.0,
                       bid=px - 0.01, ask=px + 0.01, mid=px,
                       stc=stc, won=won, n=len(g)))

print(f"序列 {len(tokens):,} | 结算标注失败 {bad} ({bad/len(tokens):.1%})")
ok = [x for x in tokens if x["won"] is not None]
by: dict[str, list] = {}
for x in ok:
    by.setdefault(x["market"], []).append(x["won"])
comp = {k: v for k, v in by.items() if len(v) == 2}
n1 = sum(1 for v in comp.values() if sum(v) == 1)
print(f"双 token 齐备 {len(comp):,}，恰好一个赢家 {n1:,} ({n1/max(len(comp),1):.1%})")
ns = [x["n"] for x in ok]
print(f"每序列成交笔数 中位={np.median(ns):.0f} p10={np.percentile(ns,10):.0f}")

with (A2 / "tokens_trades.pkl").open("wb") as fh:
    pickle.dump(tokens, fh)
print("saved", A2 / "tokens_trades.pkl")
