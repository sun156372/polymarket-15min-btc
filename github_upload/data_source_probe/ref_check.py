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

print("=" * 100)
print("1) Zenodo 三个文件的列")
print("=" * 100)
for name in ("updown_5m", "updown_15m", "updown_4h"):
    f = DS / "cache" / f"{name}.parquet"
    if not f.exists():
        print(f"{name}: 不存在")
        continue
    d = pd.read_parquet(f, columns=None)
    print(f"\n{name}: shape={d.shape}")
    print("  cols:", list(d.columns))
    low = [c for c in d.columns if any(k in c.lower() for k in ("price", "ref", "spot", "index", "underlying", "oracle"))]
    print("  含 price/ref/spot 的列:", low)

print("\n" + "=" * 100)
print("2) A2 crypto_prices 结构")
print("=" * 100)
cp = pd.read_parquet(DS / "a2" / "ref" / "crypto_prices_2026-03-06.parquet")
print("cols:", list(cp.columns))
print("shape:", cp.shape)
print(cp.head(5).to_string(index=False))
if "timestamp" in cp.columns:
    t = pd.to_datetime(cp["timestamp"], utc=True)
    print("时间范围:", t.min(), "→", t.max())
    print("采样间隔（秒）分布:", t.sort_values().diff().dt.total_seconds().value_counts().head(6).to_dict())
if "asset" in cp.columns:
    print("asset 取值:", cp["asset"].value_counts().to_dict())

print("\n" + "=" * 100)
print("3) A2 price_history 结构")
print("=" * 100)
ph = pd.read_parquet(DS / "a2" / "ref" / "price_history_2026-03-06.parquet")
print("cols:", list(ph.columns))
print("shape:", ph.shape)
print(ph.head(4).to_string(index=False))
if "timestamp" in ph.columns:
    t = pd.to_datetime(ph["timestamp"], utc=True)
    print("时间范围:", t.min(), "→", t.max())
    print("每市场行数中位:", ph.groupby("market_id").size().median() if "market_id" in ph.columns else "n/a")
    print("每市场 token 数:", ph.groupby("market_id")["token_id"].nunique().value_counts().to_dict() if "token_id" in ph.columns else "n/a")
