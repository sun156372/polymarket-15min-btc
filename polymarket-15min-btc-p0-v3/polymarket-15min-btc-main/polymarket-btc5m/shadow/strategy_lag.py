"""策略 B：momentum_lag（BTC 60 秒涨 + 赔率停在 0.60~0.70 + 近 10 秒未跟跌）。

与主模型**完全独立**：不读模型概率，只用
  1) BTC 1 秒参考价（`refs.RefSeries`）
  2) Up token 的盘口中间价与最优档挂单量
入场吃 ask（taker），持有 60 秒后吃 bid 卖出，双边按 0.07·p·(1−p) 计费。

所有记录写进同一张表，用 `strategy='momentum_lag'` 区分，便于和主模型对比。
P0 遥测只补时间戳/费用/路径观测，不改任何入场、过滤、平仓条件。
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass

import common
from common import (HOLD_S, LAG_ENTRY_SFO_MAX, LAG_ENTRY_SFO_MIN, LAG_LOOKBACK_S,
                    LAG_MID_NO_DROP, LAG_MODEL_VERSION, LAG_PX_HI, LAG_PX_LO,
                    LAG_REF_RET_MIN, MIN_ASK_SIZE, config_fingerprint, elapsed_ms,
                    leg_fees, mark_price, mono_ns, now_ms as wall_ms, setup_log, TICK)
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
    # None = 尚无有效 bid；结算回退 entry，再用 max(0)/min(0) 约束方向。
    best_bid: float | None = None
    worst_bid: float | None = None
    entry_ms: int = 0
    last_path_ms: int = -1


class LagStrategy:
    def __init__(self, store, qty: float = 50.0) -> None:
        self.store = store
        self.qty = qty
        self.model_version = LAG_MODEL_VERSION
        self.config_hash = config_fingerprint(STRATEGY, qty=qty)
        # P0：按 signal_id 存，同一 token 的持仓不再互相覆盖（旧 dict 以 token 为键）。
        self.pos: dict[int, LagPos] = {}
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

    def _record_path(self, pos: LagPos, ts_ms: int, mk, bid: float | None,
                     ask: float | None) -> None:
        """规则策略 B 没有概率模型：p_model 明确写 NULL，不拿 mid/p 冒充模型概率。"""
        if ts_ms == pos.last_path_ms:
            return
        sfo = round((ts_ms - mk.slot_epoch * 1000) / 1000.0, 3)
        self.store.add_position_path(
            pos.sid, int(ts_ms), bid, ask, None, mark_price(bid, ask), sfo)
        pos.last_path_ms = int(ts_ms)

    # ------------------------------------------------------------ 主入口
    def tick(self, now_s: int, mk, books: dict, refs: RefSeries,
             tick_ms: int | None = None) -> None:
        t0_ns = mono_ns()                       # 真实延迟起点（单调时钟）
        tick_ts = wall_ms() if tick_ms is None else int(tick_ms)
        if mk is None:
            return
        up = mk.up
        if not up:
            return
        for tok, book in books.items():
            top = self._top(book)
            if top is not None:
                self.mid_hist[tok].append((now_s, round(top[0], 4)))

        self._close_due(now_s, mk, books, tick_ts)

        if any(p.token == up for p in self.pos.values()) or mk.slug in self.done:
            return
        sfo = now_s - mk.slot_epoch
        if not (LAG_ENTRY_SFO_MIN <= sfo <= LAG_ENTRY_SFO_MAX):
            return
        book = books.get(up)
        if book is None:
            return
        if not common.book_is_fresh(book.last_evt_ms, tick_ts, common.BOOK_MAX_AGE_MS):
            self.last_skip["stale"] = f"age_ms={tick_ts - int(book.last_evt_ms or 0)}"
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
        # latency_ms 改为 tick 起点 → 发单前的真实耗时；不再用墙钟减整秒（会被整秒粒度主导）。
        submit_ns = mono_ns()
        latency = elapsed_ms(t0_ns, submit_ns)
        feats = {"rule": STRATEGY, "ref_ret_60": round(r60, 6), "mid_10s_ago": m10,
                 "dmid_10": round(mid - m10, 4), "ask_size": asz}
        fill_ns = mono_ns()
        with self.store.transaction():
            sid = self.store.add_signal({
                "ts": now_s, "ts_ms": tick_ts, "slug": mk.slug, "token_id": up,
                "outcome": mk.token_outcome(up), "sfo": sfo, "stc": 300 - sfo,
                "p": round(mid, 4), "px": round(mid, 4), "bid": bb, "ask": ba,
                "spread": round(ba - bb, 4), "ask_size": asz, "bid_size": bsz,
                "feats": feats, "strategy": STRATEGY, "model_version": self.model_version,
                "config_hash": self.config_hash})
            if sid is not None:
                self.store.add_execution(
                    sid, expect_price=ba, latency_ms=latency, fill_ok=1,
                    fill_price=ba, fill_ts=now_s, slippage=0.0,
                    ask_size_at_signal=asz, ask_size_at_fill=asz,
                    bid_size_at_signal=bsz, bid_size_at_fill=bsz, note="filled_taker",
                    signal_ts_ms=tick_ts, submit_ts_ms=tick_ts, fill_ts_ms=tick_ts,
                    fill_latency_ms=elapsed_ms(submit_ns, fill_ns),
                    latency_source="monotonic")
        if sid is None:
            return
        self.done.add(mk.slug)
        self.n_sig += 1
        self.n_fill += 1
        pos = LagPos(sid=sid, token=up, outcome=mk.token_outcome(up),
                     entry=ba, entry_ts=now_s, qty=self.qty, entry_ms=tick_ts)
        self.pos[sid] = pos
        self._record_path(pos, tick_ts, mk, bb, ba)
        log.info("[lag] 信号 #%d %s mid=%.3f ask=%.2f size=%.0f r60=%+.2f%% sfo=%d 延迟=%.1fms",
                 sid, mk.slug[-12:], mid, ba, asz, r60 * 100, sfo, latency)

    # ------------------------------------------------------------ 结算
    def _close_due(self, now_s: int, mk, books: dict,
                   tick_ms: int | None = None) -> None:
        tick_ts = wall_ms() if tick_ms is None else int(tick_ms)
        for sid, pos in list(self.pos.items()):
            book = books.get(pos.token)
            bb = ba = None
            fresh = False
            if book is not None:
                bb, bsz, ba, asz = book.best()
                fresh = common.book_is_fresh(book.last_evt_ms, tick_ts, common.BOOK_MAX_AGE_MS)
            if fresh and bb is not None and bb > 0:
                pos.best_bid = bb if pos.best_bid is None else max(pos.best_bid, bb)
                pos.worst_bid = bb if pos.worst_bid is None else min(pos.worst_bid, bb)
            self._record_path(pos, tick_ts, mk, bb if fresh else None, ba if fresh else None)
            due = now_s - pos.entry_ts >= HOLD_S
            end = now_s >= mk.end_epoch - 2
            if not (due or end):
                continue
            fresh_bid = fresh and bb is not None and bb > 0
            exit_bid = bb if fresh_bid else pos.entry - TICK
            exit_kind = "timeout" if due else "window_end"
            exit_reason = exit_kind if fresh_bid else f"{exit_kind}_no_bid"
            gross = exit_bid - pos.entry
            fee_entry_raw, fee_exit_raw = leg_fees(pos.entry, exit_bid)
            fee = fee_entry_raw + fee_exit_raw
            net = gross - fee
            high = pos.best_bid if pos.best_bid is not None else pos.entry
            low = pos.worst_bid if pos.worst_bid is not None else pos.entry
            mfe = max(0.0, high - pos.entry)
            mae = min(0.0, low - pos.entry)
            entry_ms = pos.entry_ms or int(pos.entry_ts) * 1000
            exit_ms = max(entry_ms, tick_ts)
            with self.store.transaction():
                self.store.add_outcome(
                    pos.sid, entry_ts=pos.entry_ts, exit_ts=now_s,
                    entry=pos.entry, exit_bid=exit_bid, hold_s=now_s - pos.entry_ts,
                    gross=round(gross, 6), fee=round(fee, 6), net=round(net, 6),
                    mfe=round(mfe, 4), mae=round(mae, 4), exit_kind=exit_kind,
                    entry_ts_ms=entry_ms, exit_ts_ms=exit_ms,
                    fee_entry=round(fee_entry_raw, 6), fee_exit=round(fee_exit_raw, 6),
                    won=int(net > 0), settlement_px=exit_bid, exit_reason=exit_reason,
                    model_version=self.model_version, config_hash=self.config_hash)
                self.pos.pop(sid, None)
            self.n_closed += 1
            log.info("[lag] 结算 #%d 买入 %.3f 卖出 %.3f 净 %+.4f",
                     pos.sid, pos.entry, exit_bid, net)
