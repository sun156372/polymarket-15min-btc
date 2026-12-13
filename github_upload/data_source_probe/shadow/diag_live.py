"""60 秒实时诊断：看 tape / book / 特征 / 概率 是否都在动。"""
from __future__ import annotations

import asyncio
import time

import numpy as np

from common import DB_PATH, load_model, setup_log
from daemon import discovery_loop, trades_loop, ws_loop
from live import Book, Tape, features
from store import Store

log = setup_log("shadow")


async def main(seconds: int = 60) -> None:
    model, meta = load_model()
    store = Store(DB_PATH)
    books: dict[str, Book] = {}
    tape = Tape()
    class E:  # 最小 engine 桩，供 ws_loop 复用
        market = None

        def _book(self, tok: str) -> Book:
            return books.setdefault(tok, Book())

    market_holder = E()
    market_holder.books = books
    market_holder.tape = tape
    market_holder.store = store

    stop = asyncio.Event()
    for coro in (ws_loop(market_holder, stop), trades_loop(market_holder, stop),
                 discovery_loop(market_holder, store, stop)):
        asyncio.create_task(coro)

    t0 = time.time()
    while time.time() - t0 < seconds:
        await asyncio.sleep(2)
        mk = market_holder.market
        if mk is None:
            print(f"[{time.time()-t0:5.1f}s] 无市场")
            continue
        now = int(time.time())
        sfo = now - mk.slot_epoch
        line = [f"[{time.time()-t0:5.1f}s] sfo={sfo:3d} tape={sum(len(v) for v in tape.rows.values()):4d}"]
        for tok in mk.tokens:
            b = books.get(tok, Book())
            bb, bsz, ba, asz = b.best()
            f = features(tape, tok, now, mk.slot_epoch)
            if f is None:
                line.append(f"{mk.token_outcome(tok)}: feats=None book={bb}/{ba}")
                continue
            x = np.array([[f.get(k, np.nan) for k in meta["feats"]]], dtype=float)
            p = float(model.predict_proba(x)[0, 1])
            line.append(f"{mk.token_outcome(tok)}: px={f['px']:.3f} vb5={f['vb_5']:.0f} vs5={f['vs_5']:.0f} "
                        f"imb5={f['imb_5']:+.2f} P={p:.3f} ask={ba} size={asz}")
        print(" | ".join(line))
    stop.set()
    store.close()
    print("诊断结束")


if __name__ == "__main__":
    asyncio.run(main(60))
