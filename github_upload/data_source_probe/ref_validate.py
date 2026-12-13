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
DAY = "2026-03-06"

cp = pd.read_parquet(DS / "a2" / "ref" / f"crypto_prices_{DAY}.parquet")
cp = cp[cp["asset"] == "BTC"].copy()
cp["ts"] = pd.to_datetime(cp["timestamp"], utc=True)
cp = cp.sort_values("ts").drop_duplicates("ts")
print(f"BTC 参考价 {len(cp)} 根，间隔中位 {cp['ts'].diff().dt.total_seconds().median():.0f}s")

ph = pd.read_parquet(DS / "a2" / "ref" / f"price_history_{DAY}.parquet")
ph["ts"] = pd.to_datetime(ph["timestamp"], utc=True)
print("price_history 市场类型:", ph["market_id"].str.extract(r"btc-updown-(5m|15m)")[0].value_counts().to_dict())

m5 = ph[ph["market_id"].str.contains("btc-updown-5m")].copy()
mk = pd.read_parquet(DS / "a2" / "markets_all.parquet")
mk5 = mk[(mk["market_type"] == "crypto_5m") & (mk["asset"] == "BTC")]
print("5m 市场数（当日 price_history）:", m5["market_id"].nunique())

# 每个市场：第一个 token 的价格与「自开盘以来 BTC 收益」的相关性
cp_ = cp.set_index("ts")["close"]
rows = []
for mid, g in m5.groupby("market_id"):
    toks = list(dict.fromkeys(g["token_id"]))
    if len(toks) != 2:
        continue
    start = pd.to_datetime(int(mid.rsplit("-", 1)[1]), unit="s", utc=True)
    gg = g.copy()
    gg["price"] = pd.to_numeric(gg["price"], errors="coerce")
    piv = gg.pivot_table(index="ts", columns="token_id", values="price", aggfunc="last")
    ref = cp_.reindex(piv.index, method="ffill")
    if ref.notna().sum() < 3:
        continue
    r0 = cp_.asof(start)
    if not np.isfinite(r0):
        continue
    dref = (ref - r0) / r0
    c1 = np.corrcoef(piv[toks[0]], dref)[0, 1] if piv[toks[0]].std() > 0 else np.nan
    c2 = np.corrcoef(piv[toks[1]], dref)[0, 1] if piv[toks[1]].std() > 0 else np.nan
    rows.append({"market_id": mid, "c1": c1, "c2": c2,
                 "p_first_start": piv[toks[0]].iloc[0], "p_second_start": piv[toks[1]].iloc[0],
                 "p_first_end": piv[toks[0]].iloc[-1], "p_second_end": piv[toks[1]].iloc[-1]})
r = pd.DataFrame(rows).dropna()
print(f"\n可算相关系数的市场: {len(r)}")
print(f"第一个 token 与参考价的相关性中位: {r['c1'].median():+.3f}   第二个: {r['c2'].median():+.3f}")
print(f"第一为正中比例: {(r['c1'] > 0).mean():.1%}   第二为正中比例: {(r['c2'] > 0).mean():.1%}")
print(f"开盘价 ~0.5 的比例: first={((r['p_first_start'] - 0.5).abs() < 0.1).mean():.1%}")

# 结算方向 vs 第一个 token 末价
res = pd.read_parquet(DS / "a2" / "resolutions_all.parquet")
print("\nresolutions cols:", list(res.columns))
print(res.head(3).to_string(index=False))
