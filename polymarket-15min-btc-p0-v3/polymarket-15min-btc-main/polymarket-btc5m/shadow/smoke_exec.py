"""确定性自检：不依赖行情，直接验证「信号 → 模拟成交 → 60 秒结算 → 入库」全链路。"""
from __future__ import annotations

import time

import numpy as np

import os

from pathlib import Path

os.environ['SHADOW_NO_FILE_LOG'] = '1'   # 自测不写正式日志

from common import DB_PATH
SMOKE_DB = DB_PATH.parent / "smoke_test.db"   # 自测库，不污染正式 shadow.db
from daemon import Engine, Pending
from live import Book, Market, Tape
from store import Store


class DummyModel:
    def predict_proba(self, X):  # noqa: ANN001, N802
        return np.array([[0.75]])


def main() -> None:
    for suf in ("", "-wal", "-shm"):
        f = Path(str(SMOKE_DB) + suf)
        if f.exists():
            f.unlink()
    store = Store(SMOKE_DB)
    mk = Market(slug="unit-test-5m", condition_id="0xunit", slot_epoch=int(time.time()) // 300 * 300,
                end_epoch=int(time.time()) // 300 * 300 + 300,
                tokens=["UPTOKEN", "DOWNTOKEN"], outcomes=["Up", "Down"])
    books = {"UPTOKEN": Book(bids={0.60: 500.0}, asks={0.61: 300.0}, last_evt_ms=int(time.time() * 1000))}
    tape = Tape()
    eng = Engine(DummyModel(), {"feats": ["px", "sfo", "stc"], "p_thr_95": 0.7},
                 store, books, tape, qty=20)
    eng.market = mk
    store.upsert_market(mk.slug, mk.condition_id, mk.slot_epoch, mk.end_epoch,
                        mk.tokens[0], mk.tokens[1])

    now = int(time.time())
    sid = store.add_signal({"ts": now, "slug": mk.slug, "token_id": "UPTOKEN", "outcome": "Up",
                            "sfo": 100, "stc": 200, "p": 0.75, "px": 0.60, "bid": 0.60, "ask": 0.61,
                            "spread": 0.01, "ask_size": 300.0, "bid_size": 500.0, "feats": {"px": 0.60}})
    assert sid, "信号入库失败"
    eng.pending[sid] = Pending(sid, "UPTOKEN", 0.61, time.time() + 2, 42.0,
                               ask_size_at_signal=300.0, bid_size_at_signal=500.0,
                               deadline_ms=int(time.time() * 1000) + 2000)

    eng._check_pending(now)          # 盘口没变 → 应成交
    assert sid in eng.positions, "模拟成交失败"
    print("✓ 模拟成交：", eng.positions[sid].entry)

    # 持有 61 秒，期间 bid 先跌到 0.55 再回到 0.66
    for dt, bid in ((10, 0.55), (30, 0.62), (61, 0.66)):
        books["UPTOKEN"] = Book(bids={bid: 400.0}, asks={bid + 0.01: 200.0},
                                last_evt_ms=int(time.time() * 1000))
        eng._close_due(now + dt)
    assert sid not in eng.positions, "结算未触发"
    print("✓ 60 秒结算已写入")

    row = store.db.execute(
        "SELECT e.expect_price,e.latency_ms,e.fill_ok,e.fill_price,e.slippage,o.entry,o.exit_bid,"
        "o.gross,o.fee,o.net,o.mfe,o.mae FROM executions e JOIN outcomes o ON o.signal_id=e.signal_id "
        "WHERE e.signal_id=?", (sid,)).fetchone()
    print("  expect=%.3f latency=%.0fms fill=%d price=%.3f slip=%+.3f entry=%.3f exit=%.3f "
          "gross=%+.3f fee=%.3f net=%+.3f mfe=%+.3f mae=%+.3f" % row)
    assert row[2] == 1 and abs(row[9] - (row[6] - row[5] - row[8])) < 1e-6, "净收益口径不一致"
    store.summary()
    print("✓ 全部断言通过")
    store.db.execute("DELETE FROM signals WHERE slug=?", (mk.slug,))
    store.db.execute("DELETE FROM markets WHERE slug=?", (mk.slug,))
    store.db.commit()
    store.close()


if __name__ == "__main__":
    main()
