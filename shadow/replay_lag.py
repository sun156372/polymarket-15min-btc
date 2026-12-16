"""回放验证：把 250ms 全档 L2 当成「实时行情」喂给影子盘里的策略 B，
走和线上完全相同的代码路径（LagStrategy + Store + SQLite），产出可对照的 A/B 记录。

    python replay_lag.py --start 2026-10-03 --days 3

不联网、不下单，只验证链路和统计。
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("SHADOW_NO_FILE_LOG", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from live import Book, Market  # noqa: E402
from refs import RefSeries  # noqa: E402
from store import Store  # noqa: E402
from strategy_lag import LagStrategy  # noqa: E402

ND = Path(os.environ.get("PM_NEWDATA") or ROOT / "data_source_probe" / "newdata")


def load_refs(path: Path, t0: int, t1: int) -> RefSeries:
    d = pd.read_parquet(path, columns=["sec", "close"])
    d = d[(d.sec >= t0 - 120) & (d.sec <= t1)].sort_values("sec")
    refs = RefSeries(keep=len(d) + 10)
    for sec, close in zip(d.sec.to_numpy(), d.close.to_numpy()):
        refs.add(int(sec), float(close))
    print(f"参考价 {len(d):,} 根 1 秒 K 线  ({path.name})")
    return refs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-10-03")
    ap.add_argument("--days", type=int, default=3)
    ap.add_argument("--qty", type=float, default=50.0)
    ap.add_argument("--db", default=str(Path(__file__).parent / "replay_lag.db"))
    a = ap.parse_args()

    t0 = int(datetime.strptime(a.start, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())
    t1 = t0 + a.days * 86400

    d = pd.read_parquet(ND / "btc_250ms.parquet",
                        columns=["market_slug", "outcome", "captured_at", "seconds_to_close",
                                 "best_bid", "best_ask", "ask_sizes", "bid_sizes"])
    d = d[d.outcome == "Up"].copy()
    d["sec"] = d.captured_at.dt.tz_localize(None).astype("datetime64[s]").astype("int64")
    d = d[(d.sec >= t0) & (d.sec < t1)]
    print(f"盘口 {len(d):,} 行 / {d.market_slug.nunique()} 市场")

    refs = load_refs(ND / "binance_oct" / "btc_1s_2026-10.parquet", t0, t1)

    db = Path(a.db)
    if db.exists():
        db.unlink()
    store = Store(db)
    lag = LagStrategy(store, qty=a.qty)

    n_tick = 0
    for slug, g in d.groupby("market_slug", sort=True):
        win = g.sort_values("sec")
        slot = int(slug.split("-")[-1])
        mk = Market(slug=slug, condition_id=slug, slot_epoch=slot, end_epoch=slot + 300,
                    tokens=[slug + ":up", slug + ":down"], outcomes=["Up", "Down"])
        secs = win.sec.to_numpy()
        bid = win.best_bid.to_numpy()
        ask = win.best_ask.to_numpy()
        bsz = win.bid_sizes.map(lambda x: float(x[0]) if len(x) else 0.0).to_numpy()
        asz = win.ask_sizes.map(lambda x: float(x[0]) if len(x) else 0.0).to_numpy()

        for sec in range(slot + 30, slot + 300):
            j = int(np.searchsorted(secs, sec, side="right")) - 1
            if j < 0:
                continue
            book = Book()
            book.apply_book([{"price": float(bid[j]), "size": float(bsz[j])}],
                            [{"price": float(ask[j]), "size": float(asz[j])}])
            lag.tick(sec, mk, {mk.tokens[0]: book}, refs)
            n_tick += 1

    print(f"\n共驱动 {n_tick:,} 次 tick")
    print(f"策略 B：信号 {lag.n_sig} / 成交 {lag.n_fill} / 结算 {lag.n_closed}")
    s = store.by_strategy().get("momentum_lag", {})
    if s.get("closed"):
        print(f"  平均净 {s['avg_net']:+.4f} / 合计净 {s['sum_net']:+.4f} / 胜率 {s['win_rate']:.1%}")
    rows = store.db.execute(
        "SELECT s.ts, s.slug, s.ask, o.entry, o.exit_bid, o.gross, o.fee, o.net"
        " FROM signals s LEFT JOIN outcomes o ON o.signal_id = s.id ORDER BY s.ts").fetchall()
    print(f"\n{'时间':19s} {'市场':22s} {'信号价':>6} {'成交':>6} {'卖出':>6} {'毛':>7} {'净':>7}")
    for r in rows:
        ts = datetime.fromtimestamp(r[0], timezone.utc).strftime("%m-%d %H:%M:%S")
        f = lambda v: f"{v:+.4f}" if v is not None else "—"      # noqa: E731
        print(f"{ts:19s} {r[1][-22:]:22s} {r[2]:6.3f} {r[3] if r[3] else 0:6.3f} "
              f"{r[4] if r[4] else 0:6.3f} {f(r[5]):>7} {f(r[7]):>7}")
    store.close()
    print(f"\n数据库 → {db}")


if __name__ == "__main__":
    main()
