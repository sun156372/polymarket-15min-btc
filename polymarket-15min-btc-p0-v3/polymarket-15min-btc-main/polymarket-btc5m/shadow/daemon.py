"""影子交易守护进程：实时特征 → 模型概率 → 模拟成交 → 60 秒后结算，全程落 SQLite。

用法：
    python daemon.py --minutes 240          # 跑 4 小时
    python daemon.py --minutes 5 --verbose  # 冒烟测试
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:                 # 允许从任意目录 `python shadow/daemon.py` 或 `python -m`
    sys.path.insert(0, str(_HERE))

from common import (DB_PATH, EDGE_MIN, ENTRY_SFO_MAX, HOLD_S, LOG_DIR,  # noqa: E402
                    MIN_ASK_SIZE, SLOT_S, TICK, TRADES, WS_MARKET, config_fingerprint,
                    elapsed_ms, leg_fees, load_model, mark_price, model_version, mono_ns,
                    now_ms as wall_ms, setup_log, to_thread)
import common  # noqa: E402  (P0 开关用模块属性读取，便于自检脚本覆盖)
from live import Book, Market, Tape, _get_json, discover, ensure_book, features  # noqa: E402
from refs import RefSeries, refs_loop  # noqa: E402
from store import Store  # noqa: E402
from strategy_lag import LagStrategy  # noqa: E402

import numpy as np  # noqa: E402  (必须在 common 把 SHADOW_LIBS 加入 sys.path 之后导入)

log = setup_log("shadow")

FEATS_ORDER: list[str] = []          # 由模型元数据填充
P_THR = 0.5
QTY = 50.0


@dataclass
class Pending:
    sid: int
    token: str
    expect: float
    deadline: float
    latency_ms: float
    submit_mono_ns: int = 0
    signal_ts_ms: int = 0
    p_model: float | None = None
    # P0：下单时刻的原始最优档深度（之后撮合更新只写 *_at_fill，不覆盖这里的值）
    ask_size_at_signal: float | None = None
    bid_size_at_signal: float | None = None
    deadline_ms: int = 0


@dataclass
class Position:
    sid: int
    token: str
    outcome: str
    entry: float
    entry_ts: int
    qty: float
    # 不再用 0/1 充当"尚未观测"的哨兵：None 表示尚无有效 bid，结算时回退 entry。
    bid_best: float | None = None
    bid_worst: float | None = None
    path: list = field(default_factory=list)
    p_model: float | None = None
    entry_ms: int = 0
    last_path_ms: int = -1


class Engine:
    def __init__(self, model, meta, store: Store, books: dict[str, Book], tape: Tape,
                 qty: float = 50.0, edge_min: float = EDGE_MIN) -> None:
        global FEATS_ORDER, P_THR
        FEATS_ORDER = meta["feats"]
        P_THR = float(getattr(__import__("common"), "P_THR_OVERRIDE", 0.0) or meta.get("p_thr_95", 0.70))
        self.model = model
        self.meta = meta
        self.store = store
        self.books = books
        self.tape = tape
        self.refs = RefSeries()
        self.lag = LagStrategy(store, qty=qty)
        self.qty = qty
        self.edge_min = edge_min
        self.model_version = model_version(meta)
        self.config_hash = config_fingerprint(
            "model", meta=meta, qty=qty, edge_min=edge_min, p_thr=P_THR)
        self.market: Market | None = None
        self.pending: dict[int, Pending] = {}
        # P0：按 signal_id 存，同一 token 的持仓不再互相覆盖。
        self.positions: dict[int, Position] = {}
        self.n_sig = self.n_fill = self.n_closed = 0
        self.watch = {"tick": 0, "feat_ok": 0, "p_pass": 0, "edge_pass": 0, "size_pass": 0,
                      "p_max": 0.0, "t0": time.time()}

    # ------------------------------------------------------------ 工具
    def _book(self, tok: str) -> Book:
        return self.books.setdefault(tok, Book())

    def _has_position(self, tok: str) -> bool:
        return any(p.token == tok for p in self.positions.values())

    def _has_pending(self, tok: str) -> bool:
        return any(p.token == tok for p in self.pending.values())

    def _book_fresh(self, tok: str, tick_ts: int) -> bool:
        book = self.books.get(tok)
        return bool(book is not None and common.book_is_fresh(
            book.last_evt_ms, tick_ts, common.BOOK_MAX_AGE_MS))

    def _feat_vec(self, f: dict) -> np.ndarray:
        return np.array([[f.get(k, float("nan")) for k in FEATS_ORDER]], dtype=float)

    # ------------------------------------------------------------ 主循环
    def tick(self, now_s: int, tick_ms: int | None = None) -> None:
        t0_ns = mono_ns()                        # 本次 tick 起点：真实延迟只用单调时钟
        tick_ts = wall_ms() if tick_ms is None else int(tick_ms)
        mk = self.market
        self.watch["tick"] += 1
        if time.time() - self.watch["t0"] >= 30:
            w = self.watch
            log.info("状态：%d 秒内特征可用 %d 次，最大 P=%.3f，过阈值 %d，过边际 %d，过深度 %d",
                     int(time.time() - w["t0"]), w["feat_ok"], w["p_max"], w["p_pass"],
                     w["edge_pass"], w["size_pass"])
            self.watch.update({"feat_ok": 0, "p_pass": 0, "edge_pass": 0, "size_pass": 0,
                               "p_max": 0.0, "t0": time.time()})
        if mk is None:
            return
        sfo = now_s - mk.slot_epoch

        # 1) 成交与结算先跑：必须在入场窗口判断之前，否则 180 秒之后开出/持有的仓位永远等不到结算
        self._check_pending(now_s, tick_ts)
        self._close_due(now_s, tick_ts)

        # 2) 策略 B（momentum_lag）：与模型完全独立，自带窗口与风控
        try:
            self.lag.tick(now_s, mk, self.books, self.refs, tick_ms=tick_ts)
        except Exception as e:  # noqa: BLE001
            self.store.event("lag_error", f"{type(e).__name__}: {e}")
            log.exception("策略 B tick 异常")

        # 3) 主模型入场开关（P0 起默认暂停，仅采集 momentum_lag 与结算已有持仓）
        if not common.MODEL_ENTRY_ENABLED:
            if sfo < 60 or sfo > ENTRY_SFO_MAX:
                self._drain_pending(now_s, force=True, tick_ms=tick_ts)
            return

        # 主模型只在 ENTRY_SFO_MAX（180 秒）之前开仓
        if sfo < 60 or sfo > ENTRY_SFO_MAX:
            self._drain_pending(now_s, force=True, tick_ms=tick_ts)
            return

        # 4) 每个 token 推理
        for tok in mk.tokens:
            if self._has_position(tok) or self._has_pending(tok):
                continue
            f = features(self.tape, tok, now_s, mk.slot_epoch)
            if f is None:
                continue
            self.watch["feat_ok"] += 1
            p = float(self.model.predict_proba(self._feat_vec(f))[0, 1])
            bb, bsz, ba, asz = self._book(tok).best()
            if ba is None or asz is None:
                continue
            # P0：陈旧盘口禁止开仓撮合（Book.last_evt_ms 由 WS 行情写入）
            if not self._book_fresh(tok, tick_ts):
                continue
            px = f["px"]
            if not (0.15 < px < 0.85):
                continue
            self.watch["p_max"] = max(self.watch["p_max"], p)
            if p < P_THR:
                continue
            self.watch["p_pass"] += 1
            if (p - ba) <= self.edge_min:
                continue
            self.watch["edge_pass"] += 1
            if asz < MIN_ASK_SIZE:
                continue
            self.watch["size_pass"] += 1
            raw_age = tick_ts - int(self._book(tok).last_evt_ms or tick_ts)
            book_age = max(0.0, float(raw_age))
            # 从 tick 开始到模拟发单命中的真实计算/排队耗时（毫秒，单调时钟，不受时钟回拨影响）。
            submit_ns = mono_ns()
            latency = elapsed_ms(t0_ns, submit_ns)
            rec = {"ts": now_s, "ts_ms": tick_ts, "slug": mk.slug, "token_id": tok,
                   "outcome": mk.token_outcome(tok), "sfo": sfo, "stc": 300 - sfo,
                   "p": round(p, 4), "px": px, "bid": bb, "ask": ba,
                   "spread": round(ba - bb, 4) if bb is not None else None,
                   "ask_size": asz, "bid_size": bsz, "feats": f,
                   "strategy": "model", "model_version": self.model_version,
                   "config_hash": self.config_hash}
            with self.store.transaction():
                sid = self.store.add_signal(rec)
                if sid is not None:
                    self.store.add_execution(
                        sid, expect_price=ba, latency_ms=latency, fill_ok=0,
                        fill_price=None, fill_ts=None, slippage=None,
                        ask_size_at_signal=asz, ask_size_at_fill=None,
                        bid_size_at_signal=bsz, bid_size_at_fill=None,
                        note="pending", signal_ts_ms=tick_ts, submit_ts_ms=tick_ts,
                        latency_source="monotonic")
            if sid is None:
                continue
            self.n_sig += 1
            self.pending[sid] = Pending(
                sid, tok, ba, time.time() + 2.0, latency,
                submit_mono_ns=submit_ns, signal_ts_ms=tick_ts, p_model=p,
                ask_size_at_signal=asz, bid_size_at_signal=bsz,
                deadline_ms=tick_ts + 2000)
            log.info("信号 #%d %s %s P=%.3f ask=%.2f size=%.0f sfo=%d 延迟=%.1fms 盘口陈旧=%.0fms",
                     sid, mk.slug[-12:], rec["outcome"], p, ba, asz, sfo, latency, book_age)

    # ------------------------------------------------------------ 成交模拟
    def _record_main_path(self, pos: Position, now_s: int, tick_ts: int,
                          bb: float | None, ba: float | None) -> None:
        """把主模型持仓的一个时点写入 position_path（同一 tick 幂等去重）。"""
        if tick_ts == pos.last_path_ms or self.market is None:
            return
        sfo = round((tick_ts - self.market.slot_epoch * 1000) / 1000.0, 3)
        self.store.add_position_path(
            pos.sid, tick_ts, bb, ba, pos.p_model, mark_price(bb, ba), sfo)
        pos.last_path_ms = tick_ts

    def _check_pending(self, now_s: int, tick_ms: int | None = None) -> None:
        tick_ts = wall_ms() if tick_ms is None else int(tick_ms)
        for sid in sorted(self.pending, key=lambda s: (self.pending[s].signal_ts_ms, s)):
            p = self.pending[sid]
            book = self.books.get(p.token)
            bb = bsz = ba = asz = None
            if book is not None:
                bb, bsz, ba, asz = book.best()
            fresh = bool(book is not None and common.book_is_fresh(
                book.last_evt_ms, tick_ts, common.BOOK_MAX_AGE_MS))
            now_ns = mono_ns()
            deadline_ms = p.deadline_ms or int(p.deadline * 1000)
            base = dict(
                expect_price=p.expect, latency_ms=p.latency_ms,
                ask_size_at_signal=p.ask_size_at_signal,
                ask_size_at_fill=asz if fresh else None,
                bid_size_at_signal=p.bid_size_at_signal,
                bid_size_at_fill=bsz if fresh else None,
                signal_ts_ms=p.signal_ts_ms, submit_ts_ms=p.signal_ts_ms,
                fill_ts_ms=tick_ts, fill_latency_ms=elapsed_ms(p.submit_mono_ns, now_ns),
                latency_source="monotonic")

            # 1) 超时优先：无论有无 ask、盘口是否新鲜，到 deadline 都必须结束 pending。
            if tick_ts > deadline_ms:
                note = "missed_2s"
                if not fresh:
                    note = "missed_2s_stale"
                elif ba is None:
                    note = "missed_2s_no_ask"
                with self.store.transaction():
                    self.store.add_execution(
                        sid, fill_ok=0, fill_price=None, fill_ts=now_s, slippage=None,
                        note=note, **base)
                self.pending.pop(sid, None)
                continue

            # 2) 陈旧盘口禁止撮合；本 tick 保持 pending，等下一条行情或 deadline。
            if not fresh or ba is None or asz is None:
                continue
            if not (ba <= p.expect + TICK and asz >= self.qty):
                continue

            # 3) 同 token 已有持仓：明确取消这笔 pending，不覆盖、不丢单。
            if self._has_position(p.token):
                with self.store.transaction():
                    self.store.add_execution(
                        sid, fill_ok=0, fill_price=None, fill_ts=now_s, slippage=None,
                        note="cancelled_duplicate_token", **base)
                    self.store.event("pending_cancelled",
                                     f"信号 {sid} 与已有同 token 持仓冲突，取消撮合")
                self.pending.pop(sid, None)
                continue

            fill_px = ba
            mk = self.market
            pos = Position(
                sid=sid, token=p.token, outcome=mk.token_outcome(p.token),
                entry=fill_px, entry_ts=now_s, qty=self.qty,
                p_model=p.p_model, entry_ms=tick_ts)
            with self.store.transaction():
                self.store.add_execution(
                    sid, fill_ok=1, fill_price=fill_px, fill_ts=now_s,
                    slippage=round(fill_px - p.expect, 4), note="filled", **base)
                self.positions[sid] = pos
                self._record_main_path(pos, now_s, tick_ts, bb, ba)
            self.n_fill += 1
            self.pending.pop(sid, None)
            log.info("成交 #%d %s @%.3f（信号价 %.3f，滑点 %+.3f）",
                     sid, mk.token_outcome(p.token), fill_px, p.expect, fill_px - p.expect)

    def _drain_pending(self, now_s: int, force: bool = False,
                       tick_ms: int | None = None) -> None:
        tick_ts = wall_ms() if tick_ms is None else int(tick_ms)
        for sid, p in list(self.pending.items()):
            with self.store.transaction():
                self.store.add_execution(
                    sid, expect_price=p.expect, latency_ms=p.latency_ms, fill_ok=0,
                    fill_price=None, fill_ts=now_s, slippage=None,
                    ask_size_at_signal=p.ask_size_at_signal, ask_size_at_fill=None,
                    bid_size_at_signal=p.bid_size_at_signal, bid_size_at_fill=None,
                    note="window_end",
                    signal_ts_ms=p.signal_ts_ms, submit_ts_ms=p.signal_ts_ms,
                    fill_ts_ms=tick_ts, fill_latency_ms=elapsed_ms(p.submit_mono_ns),
                    latency_source="monotonic")
            self.pending.pop(sid, None)

    # ------------------------------------------------------------ 结算
    def _close_due(self, now_s: int, tick_ms: int | None = None) -> None:
        tick_ts = wall_ms() if tick_ms is None else int(tick_ms)
        for sid, pos in list(self.positions.items()):
            book = self.books.get(pos.token)
            bb = bsz = ba = asz = None
            fresh = False
            if book is not None:
                bb, bsz, ba, asz = book.best()
                fresh = common.book_is_fresh(book.last_evt_ms, tick_ts, common.BOOK_MAX_AGE_MS)
            fresh_bid = fresh and bb is not None and bb > 0
            if fresh_bid:
                pos.bid_best = bb if pos.bid_best is None else max(pos.bid_best, bb)
                pos.bid_worst = bb if pos.bid_worst is None else min(pos.bid_worst, bb)
                pos.path.append(round(bb, 4))
            self._record_main_path(pos, now_s, tick_ts,
                                   bb if fresh else None, ba if fresh else None)
            if now_s - pos.entry_ts < HOLD_S and now_s < self.market.end_epoch - 2:
                continue
            exit_bid = bb if fresh_bid else pos.entry - TICK
            exit_kind = "timeout" if now_s < self.market.end_epoch - 2 else "window_end"
            exit_reason = exit_kind if fresh_bid else f"{exit_kind}_no_bid"
            gross = exit_bid - pos.entry
            # 逐腿计费：入场按 entry、出场按 exit_bid，各自应用 0.07·p·(1−p)。
            fee_entry_raw, fee_exit_raw = leg_fees(pos.entry, exit_bid)
            fee = fee_entry_raw + fee_exit_raw
            net = gross - fee
            high = pos.bid_best if pos.bid_best is not None else pos.entry
            low = pos.bid_worst if pos.bid_worst is not None else pos.entry
            mfe = max(0.0, high - pos.entry)
            mae = min(0.0, low - pos.entry)
            entry_ms = pos.entry_ms or int(pos.entry_ts) * 1000
            exit_ms = max(entry_ms, tick_ts)
            with self.store.transaction():
                self.store.add_outcome(
                    pos.sid, entry_ts=pos.entry_ts, exit_ts=now_s, entry=pos.entry,
                    exit_bid=exit_bid, hold_s=now_s - pos.entry_ts, gross=round(gross, 6),
                    fee=round(fee, 6), net=round(net, 6), mfe=round(mfe, 4), mae=round(mae, 4),
                    exit_kind=exit_kind, entry_ts_ms=entry_ms, exit_ts_ms=exit_ms,
                    fee_entry=round(fee_entry_raw, 6), fee_exit=round(fee_exit_raw, 6),
                    won=int(net > 0), settlement_px=exit_bid, exit_reason=exit_reason,
                    model_version=self.model_version, config_hash=self.config_hash)
                self.positions.pop(sid, None)
            self.n_closed += 1
            log.info("结算 #%d %s 买入 %.3f 卖出 %.3f 净 %+.4f",
                     pos.sid, pos.outcome, pos.entry, exit_bid, net)


# ---------------------------------------------------------------- 数据管道
async def ws_loop(engine: Engine, stop: asyncio.Event) -> None:
    import websockets

    books, tape = engine.books, engine.tape
    while not stop.is_set():
        mk = engine.market
        if mk is None:
            await asyncio.sleep(1)
            continue
        try:
            async with websockets.connect(WS_MARKET, open_timeout=15, ping_interval=None,
                                          max_queue=None) as ws:
                await ws.send(json.dumps({"type": "market", "assets_ids": mk.tokens,
                                          "custom_feature_enabled": True}))
                engine.store.event("ws", f"subscribed {mk.slug}")
                last_ping = time.time()
                while not stop.is_set() and time.time() < mk.end_epoch + 5:
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=2.0)
                    except asyncio.TimeoutError:
                        if time.time() - last_ping > 10:
                            await ws.send("PING")
                            last_ping = time.time()
                        continue
                    if raw == "PONG":
                        continue
                    msg = json.loads(raw)
                    for it in (msg if isinstance(msg, list) else [msg]):
                        _handle(it, engine)
                    if time.time() - last_ping > 10:
                        await ws.send("PING")
                        last_ping = time.time()
        except Exception as e:  # noqa: BLE001
            engine.store.event("ws_error", f"{type(e).__name__}: {e}")
            log.warning("WS 断开：%s，2 秒后重连", e)
            await asyncio.sleep(2)


def _handle(it: dict, engine: Engine) -> None:
    et = it.get("event_type")
    tok = it.get("asset_id")
    if et == "book" and tok:
        # 模块级行情处理器只依赖公开状态 engine.books，不能假定 Engine 的私有辅助方法存在
        # （旧版本在这里对精简引擎/桩对象调用 engine._book 导致 'E' object has no attribute '_book'）。
        b = ensure_book(engine.books, tok)
        b.apply_book(it.get("bids") or [], it.get("asks") or [])
        b.last_evt_ms = int(it.get("timestamp") or time.time() * 1000)
    elif et == "price_change":
        ts = int(it.get("timestamp") or time.time() * 1000)
        # 兼容两种公共行情格式：price_changes[*].asset_id 或顶层 asset_id 共用。
        changes = it.get("price_changes") or []
        for pc in changes:
            t = pc.get("asset_id") or tok
            if not t:
                continue
            try:
                b = ensure_book(engine.books, t)
                b.apply_change(pc.get("side", "BUY"), float(pc.get("price", 0)),
                               float(pc.get("size", 0)))
                b.last_evt_ms = ts
            except (TypeError, ValueError):
                continue
    elif et == "last_trade_price" and tok:
        ts = int(it.get("timestamp") or time.time() * 1000)
        try:
            engine.tape.add(tok, ts // 1000, it.get("side", "BUY"), float(it.get("price", 0)),
                            float(it.get("size", 0)), "", key=None)
        except (TypeError, ValueError):
            pass


async def trades_loop(engine: Engine, stop: asyncio.Event, interval: float = 2.0) -> None:
    while not stop.is_set():
        mk = engine.market
        if mk is not None:
            try:
                url = f"{TRADES}?condition={mk.condition_id}&limit=200"
                rows = await to_thread(_get_json, url)
                for r in rows:
                    try:
                        engine.tape.add(r["token_id"], int(r["timestamp"]), r["side"],
                                        float(r["price"]), float(r["size"]),
                                        r.get("proxy_wallet", ""),
                                        key=f'{r.get("transaction_hash","")}|{r["timestamp"]}|{r["token_id"]}')
                    except (KeyError, TypeError, ValueError):
                        continue
            except Exception as e:  # noqa: BLE001
                engine.store.event("trades_error", f"{type(e).__name__}: {e}")
        await asyncio.sleep(interval)


async def engine_loop(engine: Engine, stop: asyncio.Event) -> None:
    while not stop.is_set():
        now = int(time.time())
        tick_ms = wall_ms()
        try:
            engine.tick(now, tick_ms=tick_ms)
            if now % 30 == 0:                     # 长期运行：裁掉 400 秒前的逐笔与去重键
                engine.tape.prune(now - 400)
        except Exception as e:  # noqa: BLE001
            engine.store.event("engine_error", f"{type(e).__name__}: {e}")
            log.exception("tick 异常")
        await asyncio.sleep(max(0.2, 1.0 - (time.time() - now)))


async def discovery_loop(engine: Engine, store: Store, stop: asyncio.Event) -> None:
    while not stop.is_set():
        mk = engine.market
        now = int(time.time())
        if mk is None or now >= mk.end_epoch - 3:
            nxt = await to_thread(discover)
            if nxt is not None and (mk is None or nxt.slug != mk.slug):
                engine.market = nxt
                engine.books.clear()
                engine.tape.rows.clear()
                engine.tape.seen.clear()
                store.upsert_market(nxt.slug, nxt.condition_id, nxt.slot_epoch, nxt.end_epoch,
                                    nxt.tokens[0], nxt.tokens[1])
                log.info("切换市场 %s（剩余 %ds）", nxt.slug, nxt.end_epoch - now)
        await asyncio.sleep(5)


# ---------------------------------------------------------------- 入口
async def run(minutes: float, qty: float, edge: float = 0.0, db: str = "") -> None:
    if common.MODEL_ENTRY_ENABLED:
        model, meta = load_model()
    else:
        model = None
        try:
            _, meta = load_model()
        except SystemExit as e:
            log.warning("模型加载失败，但主模型入场已暂停：%s", e)
            meta = {"feats": [], "p_thr_95": 1.0, "model_version": "model_paused"}
        log.warning("主模型新开仓已暂停（SHADOW_MODEL_ENTRY_ENABLED=0）；"
                    "只运行 momentum_lag、已有持仓结算与数据采集")
    store = Store(Path(db) if db else DB_PATH)
    engine = Engine(model, meta, store, {}, Tape(), qty=qty,
                    edge_min=edge if edge > 0 else EDGE_MIN)
    orphans = store.orphan_fills()
    if orphans:
        ids = [o["signal_id"] for o in orphans]
        store.event("orphan_fills", f"count={len(orphans)} ids={ids}")
        log.warning("发现 %d 笔已成交但没有结算的孤儿单：%s（报告单列，不伪造结算）",
                    len(orphans), ids)
    order = meta["feats"]
    log.info("模型就绪：%d 特征 / P95 阈值 %.3f / 每笔 %.0f 股 / 目标 %s",
             len(order), engine.meta.get("p_thr_95", 1.0), qty,
             f"{minutes:.0f} 分钟" if minutes else "常驻（手动停止）")

    stop = asyncio.Event()
    tasks = [asyncio.create_task(c) for c in (
        ws_loop(engine, stop),
        trades_loop(engine, stop),
        engine_loop(engine, stop),
        discovery_loop(engine, store, stop),
        refs_loop(engine.refs, stop),
    )]
    t_end = time.time() + minutes * 60 if minutes else float("inf")
    try:
        while time.time() < t_end and not stop.is_set():
            await asyncio.sleep(5)
    finally:
        stop.set()
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        s = store.summary()
        log.info("结束：信号 %d / 成交 %d / 结算 %d / 平均净 %s / 合计净 %s / 胜率 %s",
                 s["signals"], s["filled"], s["closed"],
                 f"{s['avg_net']:+.4f}" if s["avg_net"] is not None else "—",
                 f"{s['sum_net']:+.4f}" if s["sum_net"] is not None else "—",
                 f"{s['win_rate']:.1%}" if s["win_rate"] is not None else "—")
        for name, v in store.by_strategy().items():
            log.info("  [%s] 信号 %d / 结算 %d（有净额 %d）/ 平均净 %s / 合计净 %s / 胜率 %s",
                     name, v["signals"], v["closed"], v.get("n_net") or 0,
                     f"{v['avg_net']:+.4f}" if v["avg_net"] is not None else "—",
                     f"{v['sum_net']:+.4f}" if v["sum_net"] is not None else "—",
                     f"{v['win_rate']:.1%}" if v["win_rate"] is not None else "—")
        store.close()


def preflight() -> int:
    """启动前自检：把所有可能让进程静默退出的原因一次性打印出来。"""
    ok = True
    print(f"python      : {sys.version.split()[0]} ({sys.executable})")
    print(f"工作目录    : {Path.cwd()}")
    print(f"仓库根目录  : {Path(__file__).resolve().parents[1]}")
    print(f"日志目录    : {LOG_DIR}")
    print(f"数据库      : {DB_PATH}")
    print(f"模型入场    : {'开启' if common.MODEL_ENTRY_ENABLED else '暂停（SHADOW_MODEL_ENTRY_ENABLED=0）'}")
    print(f"盘口新鲜度  : 最多 {common.BOOK_MAX_AGE_MS} ms（SHADOW_BOOK_MAX_AGE_MS）")

    for mod in ("numpy", "lightgbm", "websockets"):
        try:
            m = __import__(mod)
            print(f"依赖 {mod:10s}: OK {getattr(m, '__version__', '')}")
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"依赖 {mod:10s}: 缺失/异常 -> {type(e).__name__}: {e}")

    try:
        model, meta = load_model()
        n_feat = len(meta["feats"])
        x = np.zeros((1, n_feat), dtype=float)
        if n_feat >= 3:
            x[0, :3] = [60.0, 240.0, 0.5]
        p = model.predict_proba(x)[0, 1]
        print(f"模型加载    : OK  {n_feat} 特征 / P95 阈值 {meta.get('p_thr_95', 0):.3f} / 测试 P={p:.4f}")
    except BaseException as e:  # noqa: BLE001
        if common.MODEL_ENTRY_ENABLED:
            ok = False
            print(f"模型加载    : 失败 -> {e}")
        else:
            print(f"模型加载    : 警告（模型入场已暂停，不阻塞）-> {e}")

    d = LOG_DIR
    try:
        d.mkdir(parents=True, exist_ok=True)
        (d / ".write_test").write_text("ok", encoding="utf-8")
        (d / ".write_test").unlink()
        print("日志目录写入: OK")
    except OSError as e:
        ok = False
        print(f"日志目录写入: 失败 -> {e}")

    try:
        st = Store(DB_PATH)
        st.close()
        print("数据库打开  : OK")
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"数据库打开  : 失败 -> {type(e).__name__}: {e}")

    from refs import REF_URL

    import urllib.request

    def ping(name, url, parse=None):
        nonlocal ok
        t0 = time.time()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "pm-shadow/1.0"})
            with urllib.request.urlopen(req, timeout=10) as r:
                body = r.read()
                code = r.status
            extra = parse(body) if parse else ""
            print(f"网络 {name:10s}: OK {code} {time.time()-t0:.2f}s {extra}")
            return body
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"网络 {name:10s}: 失败 -> {type(e).__name__}: {e}")
            return None

    from common import GAMMA

    body = ping("Gamma", GAMMA + f"btc-updown-5m-{int(time.time()) // SLOT_S * SLOT_S}")
    cid = ""
    if body:
        try:
            rows = json.loads(body)
            mk = rows[0] if isinstance(rows, list) else rows
            cid = mk.get("conditionId") or (mk.get("raw") or {}).get("conditionId", "")
            print(f"  当前市场   : slug={mk.get('slug')} condition={cid[:16]}...")
        except Exception as e:  # noqa: BLE001
            print(f"  市场解析   : {type(e).__name__}: {e}")
    ping("Binance参考价", REF_URL, lambda b: f"rows={len(json.loads(b))}")
    if cid:
        ping("Polymarket成交", f"{TRADES}?condition={cid}&limit=1",
             lambda b: f"rows={len(json.loads(b))}")

    print("自检结果    :", "通过" if ok else "失败（先修上面标失败的项目）")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Polymarket BTC 5m 影子交易")
    ap.add_argument("--minutes", type=float, default=0.0, help="运行时长（分钟），0=一直跑到手动停止")
    ap.add_argument("--qty", type=float, default=50.0, help="模拟下单股数")
    ap.add_argument("--pmin", type=float, default=0.0, help="调试用：覆盖概率阈值（0=用模型 P95）")
    ap.add_argument("--edge", type=float, default=0.0, help="调试用：覆盖最小边际（0=用默认 0.02）")
    ap.add_argument("--db", type=str, default="", help="调试用：指定数据库路径")
    ap.add_argument("--check", action="store_true", help="只做启动前自检，不联网订阅行情")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    if a.check:
        return preflight()
    if a.verbose:
        log.setLevel(10)
    if a.pmin > 0:
        import common

        common.P_THR_OVERRIDE = a.pmin
        log.warning("调试模式：概率阈值被强制为 %.2f（正式运行请去掉 --pmin）", a.pmin)
    try:
        asyncio.run(run(a.minutes, a.qty, edge=a.edge, db=a.db))
        return 0
    except KeyboardInterrupt:
        log.info("收到中断，退出")
        return 0
    except SystemExit:
        raise
    except BaseException:
        tb = traceback.format_exc()
        print(tb, file=sys.stderr, flush=True)
        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            with (LOG_DIR / "crash.log").open("a", encoding="utf-8") as fh:
                fh.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n{tb}\n")
        except OSError:
            pass
        return 1


if __name__ == "__main__":
    sys.exit(main())
