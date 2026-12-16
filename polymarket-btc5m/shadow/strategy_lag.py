"""策略 B：momentum_lag（BTC 60 秒涨 + 赔率停在 0.60~0.70 + 近 10 秒未跟跌）。

与主模型**完全独立**：不读模型概率，只用
  1) BTC 1 秒参考价（`refs.RefSeries`）
  2) Up token 的盘口中间价与最优档挂单量
入场吃 ask（taker），持有 60 秒后吃 bid 卖出，双边按 0.07·p·(1−p) 计费。

所有记录写进同一张表，用 `strategy='momentum_lag'` 区分，便于和主模型对比。
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from collections import defaultdict, deque

from common import (FEE_RATE, HOLD_S, LAG_ENTRY_SFO_MAX, LAG_ENTRY_SFO_MIN,
                    LAG_LOOKBACK_S, LAG_MID_NO_DROP, LAG_PX_HI, LAG_PX_LO,
                    LAG_REF_RET_MIN, MIN_ASK_SIZE, TICK, setup_log)
from refs import RefSeries

log = setup_log("shadow")
STRATEGY = "momentum_lag"


@dataclass
class LagPos:
    sid: int
    token: str
    outcome: str
    entry: float
    entry_ts: int
    qty: float
    best_bid: float = 0.0
    worst_bid: float = 1.0


class LagStrategy:
    def __init__(self, store, qty: float = 50.0) -> None:
        self.store = store
        self.qty = qty
        self.pos: dict[str, LagPos] = {}
        self.mid_hist: dict[str, deque] = defaultdict(lambda: deque(maxlen=40))
        self.done: set[str] = set()          # 每个市场只做一次
        self.n_sig = self.n_fill = self.n_closed = 0
        self.last_skip: dict[str, str] = {}

    # ------------------------------------------------------------ 工具
    @staticmethod
    def _top(book):
        bb, bsz, ba, asz = book.best()
        if bb is None or ba is None:
            return None
        return (bb + ba) / 2, bb, ba, bsz, asz

    def _mid_back(self, tok: str, sec: int) -> float | None:
        for s, m in reversed(self.mid_hist[tok]):
            if s <= sec:
                return m
        return None

    # ------------------------------------------------------------ 主入口
    def tick(self, now_s: int, mk, books: dict, refs: RefSeries) -> None:
        if mk is None:
            return
        up = mk.up
        if not up:
            return
        for tok, book in books.items():
            top = self._top(book)
            if top is not None:
                self.mid_hist[tok].append((now_s, round(top[0], 4)))

        self._close_due(now_s, mk, books)

        if up in self.pos or mk.slug in self.done:
            return
        sfo = now_s - mk.slot_epoch
        if not (LAG_ENTRY_SFO_MIN <= sfo <= LAG_ENTRY_SFO_MAX):
            return
        book = books.get(up)
        if book is None:
            return
        top = self._top(book)
        if top is None:
            return
        mid, bb, ba, bsz, asz = top
        if bb >= ba:                                  # 快照出现交叉盘（bid ≥ ask）= 脏数据
            self.last_skip["crossed"] = f"bid={bb:.2f} ask={ba:.2f}"
            return
        if not (LAG_PX_LO <= mid <= LAG_PX_HI):
            self.last_skip["band"] = f"mid={mid:.3f}"
            return
        r60 = refs.ret(now_s, 60)
        if r60 is None:
            self.last_skip["noref"] = f"refs={len(refs.rows)}"
            return
        if r60 < LAG_REF_RET_MIN:
            self.last_skip["ref"] = f"r60={r60*100:+.2f}%"
            return
        m10 = self._mid_back(up, now_s - LAG_LOOKBACK_S)
        if m10 is None:
            self.last_skip["nomid10"] = f"hist={len(self.mid_hist[up])}"
            return
        if mid - m10 < -LAG_MID_NO_DROP:
            self.last_skip["drop"] = f"d10={mid-m10:+.3f}"
            return
        if asz is None or asz < max(self.qty, MIN_ASK_SIZE):
            self.last_skip["size"] = f"asz={asz}"
            return

        # taker 单：直接吃信号这一秒的 ask（第 21 轮实测 250/500/1000ms 延迟的中位滑点是 0）
        lag_s = time.time() - now_s
        latency = round(lag_s * 1000, 1) if -10 < lag_s < 10 else 0.0
        feats = {"rule": STRATEGY, "ref_ret_60": round(r60, 6), "mid_10s_ago": m10,
                 "dmid_10": round(mid - m10, 4), "ask_size": asz}
        sid = self.store.add_signal({
            "ts": now_s, "slug": mk.slug, "token_id": up, "outcome": mk.token_outcome(up),
            "sfo": sfo, "stc": 300 - sfo, "p": round(mid, 4), "px": round(mid, 4),
            "bid": bb, "ask": ba, "spread": round(ba - bb, 4), "ask_size": asz,
            "bid_size": bsz, "feats": feats, "strategy": STRATEGY})
        if sid is None:
            return
        self.done.add(mk.slug)
        self.n_sig += 1
        self.store.add_execution(sid, expect_price=ba, latency_ms=latency, fill_ok=1,
                                 fill_price=ba, fill_ts=now_s, slippage=0.0,
                                 ask_size_at_signal=asz, note="filled_taker")
        self.n_fill += 1
        self.pos[up] = LagPos(sid=sid, token=up, outcome=mk.token_outcome(up),
                              entry=ba, entry_ts=now_s, qty=self.qty)
        log.info("[lag] 信号 #%d %s mid=%.3f ask=%.2f size=%.0f r60=%+.2f%% sfo=%d 延迟=%.0fms",
                 sid, mk.slug[-12:], mid, ba, asz, r60 * 100, sfo, latency)

    # ------------------------------------------------------------ 结算
    def _close_due(self, now_s: int, mk, books: dict) -> None:
        for tok, pos in list(self.pos.items()):
            book = books.get(tok)
            bb = None
            if book is not None:
                bb, bsz, ba, asz = book.best()
            if bb:
                pos.best_bid = max(pos.best_bid, bb)
                pos.worst_bid = min(pos.worst_bid, bb)
            due = now_s - pos.entry_ts >= HOLD_S
            end = now_s >= mk.end_epoch - 2
            if not (due or end):
                continue
            exit_bid = bb if bb else pos.entry - TICK
            gross = exit_bid - pos.entry
            fee = 2 * FEE_RATE * pos.entry * (1 - pos.entry)
            self.store.add_outcome(pos.sid, entry_ts=pos.entry_ts, exit_ts=now_s,
                                   entry=pos.entry, exit_bid=exit_bid,
                                   hold_s=now_s - pos.entry_ts, gross=round(gross, 4),
                                   fee=round(fee, 4), net=round(gross - fee, 4),
                                   mfe=round((pos.best_bid or pos.entry) - pos.entry, 4),
                                   mae=round((pos.worst_bid or pos.entry) - pos.entry, 4),
                                   exit_kind="timeout" if due else "window_end")
            self.n_closed += 1
            log.info("[lag] 结算 #%d 买入 %.3f 卖出 %.3f 净 %+.4f",
                     pos.sid, pos.entry, exit_bid, gross - fee)
            del self.pos[tok]
