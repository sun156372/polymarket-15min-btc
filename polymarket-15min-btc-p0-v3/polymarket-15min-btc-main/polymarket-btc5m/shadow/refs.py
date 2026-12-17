"""BTC 参考价：Binance 公共行情（data-api.binance.vision，本机实测唯一可达的行情源）。

只取**已收盘**的 1 秒 K 线，保证和第 N 轮验证里「因果对齐」的口径一致。
"""
from __future__ import annotations

import asyncio
import json
import time
import urllib.request
from collections import deque

from common import to_thread

REF_URL = ("https://data-api.binance.vision/api/v3/klines"
           "?symbol=BTCUSDT&interval=1s&limit=3")


class RefSeries:
    """(秒, 收盘价) 环形序列，够回看 10 分钟。"""

    def __init__(self, keep: int = 900) -> None:
        self.rows: deque[tuple[int, float]] = deque(maxlen=keep)
        self.last_fetch = 0.0
        self.fails = 0

    def add(self, sec: int, close: float) -> None:
        if self.rows and sec <= self.rows[-1][0]:
            return
        self.rows.append((int(sec), float(close)))

    def close_at(self, sec: int) -> float | None:
        """<= sec 的最近一根收盘价。"""
        for s, c in reversed(self.rows):
            if s <= sec:
                return c
        return None

    def ret(self, sec: int, look: int = 60) -> float | None:
        c1 = self.close_at(sec)
        c0 = self.close_at(sec - look)
        if c1 is None or c0 is None or c0 <= 0:
            return None
        return c1 / c0 - 1.0

    def ready(self, sec: int, look: int = 60) -> bool:
        return self.ret(sec, look) is not None


def fetch_closed_klines(timeout: float = 8.0) -> list[tuple[int, float]]:
    """返回 [(开盘秒, 收盘价)]，只保留已经收盘的秒。"""
    req = urllib.request.Request(REF_URL, headers={"User-Agent": "pm-shadow/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        rows = json.loads(r.read())
    now_ms = int(time.time() * 1000)
    out = []
    for k in rows:
        if int(k[6]) >= now_ms:            # close_time 还没过 → 未收盘，丢弃
            continue
        out.append((int(k[0]) // 1000, float(k[4])))
    return out


async def refs_loop(refs: RefSeries, stop: asyncio.Event, interval: float = 1.0) -> None:
    announced = False
    while not stop.is_set():
        try:
            for sec, close in await to_thread(fetch_closed_klines):
                refs.add(sec, close)
            refs.last_fetch = time.time()
            refs.fails = 0
            if not announced and refs.rows:
                announced = True
                from common import setup_log

                r60 = refs.ret(refs.rows[-1][0], 60)
                setup_log("shadow").info(
                    "参考价就绪：最新 %.2f（%s），60 秒变化 %s",
                    refs.rows[-1][1], time.strftime("%H:%M:%S", time.localtime(refs.rows[-1][0])),
                    f"{r60*100:+.3f}%" if r60 is not None else "待积累")
        except Exception as e:  # noqa: BLE001
            refs.fails += 1
            if refs.fails in (1, 10, 100):
                from common import setup_log

                setup_log("shadow").warning("参考价拉取失败（第 %d 次）：%s", refs.fails, e)
        await asyncio.sleep(interval)
