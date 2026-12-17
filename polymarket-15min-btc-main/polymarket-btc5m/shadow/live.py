"""实时数据层：Gamma 发现、WSS 订单簿、REST 逐笔、特征对齐（与 tape_ml.panel 同口径）。"""
from __future__ import annotations

import asyncio
import json
import math
import time
import urllib.request
from collections import deque
from dataclasses import dataclass, field

from common import (ENTRY_SFO_MAX, GAMMA, PX_HI, PX_LO, SLOT_S, TRADES,  # noqa: F401
                    WS_MARKET, setup_log)

log = setup_log("shadow")


# ---------------------------------------------------------------- 市场发现
@dataclass
class Market:
    slug: str
    condition_id: str
    slot_epoch: int
    end_epoch: int
    tokens: list[str]
    outcomes: list[str]
    question: str = ""

    @property
    def up(self) -> str | None:
        return self.tokens[0] if len(self.tokens) == 2 else None

    def token_outcome(self, tok: str) -> str:
        try:
            return self.outcomes[self.tokens.index(tok)]
        except (ValueError, IndexError):
            return "?"


def _get_json(url: str, timeout: float = 15.0):
    req = urllib.request.Request(url, headers={"User-Agent": "pm-shadow/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def discover(slot: int | None = None) -> Market | None:
    """按 btc-updown-5m-<epoch> 直接取当前窗口。"""
    slot = slot or int(time.time()) // SLOT_S * SLOT_S
    for ep in (slot, slot + SLOT_S):
        slug = f"btc-updown-5m-{ep}"
        try:
            rows = _get_json(GAMMA + slug)
        except Exception as e:  # noqa: BLE001
            log.debug("discover %s 失败: %s", slug, e)
            rows = []
        if not rows:
            continue
        m = rows[0]
        toks = json.loads(m.get("clobTokenIds") or "[]")
        outs = json.loads(m.get("outcomes") or "[]")
        if len(toks) != 2:
            continue
        return Market(slug=slug, condition_id=m.get("conditionId"), slot_epoch=ep,
                      end_epoch=ep + SLOT_S, tokens=toks, outcomes=outs,
                      question=m.get("question") or "")
    return None


# ---------------------------------------------------------------- 订单簿
@dataclass
class Book:
    bids: dict[float, float] = field(default_factory=dict)
    asks: dict[float, float] = field(default_factory=dict)
    last_evt_ms: int = 0

    def best(self) -> tuple[float | None, float | None, float | None, float | None]:
        bb = max(self.bids) if self.bids else None
        ba = min(self.asks) if self.asks else None
        return bb, self.bids.get(bb, 0.0) if bb else None, ba, self.asks.get(ba, 0.0) if ba else None

    def apply_book(self, bids, asks) -> None:
        self.bids = {float(x["price"]): float(x["size"]) for x in bids if float(x.get("size", 0)) > 0}
        self.asks = {float(x["price"]): float(x["size"]) for x in asks if float(x.get("size", 0)) > 0}

    def apply_change(self, side: str, price: float, size: float) -> None:
        book = self.bids if side.upper() == "BUY" else self.asks
        if size <= 0:
            book.pop(price, None)
        else:
            book[price] = size


def ensure_book(books: dict[str, Book], tok: str) -> Book:
    """取（必要时创建）token 的盘口。

    WS 处理器与 Engine 共用这个入口，不再依赖 Engine 的私有 `_book` 方法；
    因此最小化诊断桩/测试桩也能直接复用行情管线。
    """
    return books.setdefault(tok, Book())


# ---------------------------------------------------------------- 逐笔成交
@dataclass
class Tape:
    """按 token 存逐笔：(秒, 主动方向, 价, 量, 钱包)。"""

    rows: dict[str, deque] = field(default_factory=dict)
    seen: dict[str, int] = field(default_factory=dict)   # 去重键 -> 秒（可裁剪，避免长期泄漏）

    def add(self, tok: str, ts_s: int, side: str, px: float, sz: float, wallet: str = "",
            key: str | None = None) -> bool:
        k = key or f"{tok}|{ts_s}|{side}|{px}|{sz}|{wallet}"
        if k in self.seen:
            return False
        self.seen[k] = ts_s
        self.rows.setdefault(tok, deque(maxlen=20000)).append((ts_s, side.upper(), px, sz, wallet))
        return True

    def window(self, tok: str, t0: int, t1: int):
        """deque 按时间有序，从右往左扫到 t0 之前即可停（避免每次全表扫描）。"""
        dq = self.rows.get(tok)
        if not dq:
            return []
        out = []
        for r in reversed(dq):
            if r[0] < t0:
                break
            if r[0] <= t1:
                out.append(r)
        out.reverse()
        return out

    def prune(self, cutoff_s: int, max_keys: int = 50000) -> None:
        """丢掉 cutoff 之前的逐笔与去重键；特征只回看 60 秒，留 400 秒足够。"""
        for dq in self.rows.values():
            while dq and dq[0][0] < cutoff_s:
                dq.popleft()
        if len(self.seen) > max_keys:
            for k in [k for k, ts in self.seen.items() if ts < cutoff_s]:
                del self.seen[k]


# ---------------------------------------------------------------- 特征
def _px_at(tape: Tape, tok: str, sec: int, look: int = 5) -> float:
    """取 <= sec 的最近成交价（最多回看 look 秒，与训练 ffill(limit=5) 对齐）。"""
    for s in range(sec, sec - look - 1, -1):
        w = [r for r in tape.window(tok, s, s)]
        if w:
            w.sort(key=lambda r: r[0])
            return float(w[-1][2])
    return float("nan")


def features(tape: Tape, tok: str, now_s: int, slot_epoch: int) -> dict | None:
    sfo = now_s - slot_epoch
    if sfo < 60 or sfo > 299:  # ret_60 与 dpx_30 都需要历史
        return None
    px = _px_at(tape, tok, now_s)
    if not math.isfinite(px) or not (0.02 < px < 0.98):
        return None

    secs = list(range(now_s - 60, now_s + 1))
    vb = [0.0] * len(secs)
    vs = [0.0] * len(secs)
    n = [0] * len(secs)
    amt = [0.0] * len(secs)
    mx = [0.0] * len(secs)
    wallets = [set() for _ in secs]
    for i, s in enumerate(secs):
        for (ts, side, p, sz, wal) in tape.window(tok, s, s):
            if side == "BUY":
                vb[i] += sz
            else:
                vs[i] += sz
            n[i] += 1
            amt[i] += p * sz
            mx[i] = max(mx[i], sz)
            if wal:
                wallets[i].add(wal)
    n_maker = [len(w) for w in wallets]

    def roll(arr, w):
        return sum(arr[-w:])

    def roll_mean(arr, w):
        return sum(arr[-w:]) / w

    dpx = {w: px - _px_at(tape, tok, now_s - w) for w in (5, 10, 30)}
    px60 = _px_at(tape, tok, now_s - 60)
    f = {
        "sfo": float(sfo), "stc": float(SLOT_S - sfo), "px": px,
        "dpx_5": dpx[5], "dpx_10": dpx[10], "dpx_30": dpx[30],
        "ret_60": (px / px60 - 1.0) if math.isfinite(px60) and px60 > 0 else float("nan"),
        "dnotional_5": roll(amt, 5),
    }
    for w in (5, 10):
        b, s_ = roll(vb, w), roll(vs, w)
        tot = b + s_
        f[f"vb_{w}"], f[f"vs_{w}"] = b, s_
        f[f"imb_{w}"] = (b - s_) / (tot + 1e-9)
        f[f"n_{w}"] = float(roll(n, w))
        f[f"avg_sz_{w}"] = tot / f[f"n_{w}"] if f[f"n_{w}"] else float("nan")
        f[f"maxsz_{w}"] = max(mx[-w:]) if w <= len(mx) else max(mx)
        f[f"maker_{w}"] = roll_mean(n_maker, w)
    f["absorb_sell_5"] = f["vs_5"] if dpx[5] > -0.01 else 0.0
    f["break_sell_5"] = f["vs_5"] if dpx[5] < -0.02 else 0.0
    f["absorb_buy_5"] = f["vb_5"] if dpx[5] < 0.01 else 0.0
    f["break_buy_5"] = f["vb_5"] if dpx[5] > 0.02 else 0.0
    return f
