"""SQLite 落盘层：市场 / 信号 / 模拟执行 / 结果 / 异常。"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from common import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS markets (
    slug         TEXT PRIMARY KEY,
    condition_id TEXT,
    slot_epoch   INTEGER,
    end_epoch    INTEGER,
    up_token     TEXT,
    down_token   TEXT,
    seen_at      INTEGER
);
CREATE TABLE IF NOT EXISTS signals (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    ts        INTEGER,           -- 信号产生的那一秒（unix）
    slug      TEXT,
    token_id  TEXT,
    outcome   TEXT,              -- Up / Down
    sfo       INTEGER,
    stc       INTEGER,
    p         REAL,
    px        REAL,              -- 该 token 的最近成交价
    bid       REAL,
    ask       REAL,
    spread    REAL,
    ask_size  REAL,
    bid_size  REAL,
    feats     TEXT,              -- 完整特征 JSON
    strategy  TEXT DEFAULT 'model', -- model / momentum_lag
    UNIQUE(ts, token_id)
);
CREATE INDEX IF NOT EXISTS idx_signals_slug ON signals(slug);
CREATE TABLE IF NOT EXISTS executions (
    signal_id    INTEGER PRIMARY KEY,
    expect_price REAL,           -- 信号时刻的 ask
    latency_ms   REAL,           -- 信号秒 → 实际发单时刻
    fill_ok      INTEGER,        -- 1 成交 / 0 未成交
    fill_price   REAL,
    fill_ts      INTEGER,
    slippage     REAL,           -- fill_price − expect_price
    ask_size_at_signal REAL,
    note         TEXT
);
CREATE TABLE IF NOT EXISTS outcomes (
    signal_id  INTEGER PRIMARY KEY,
    entry_ts   INTEGER,
    exit_ts    INTEGER,
    entry      REAL,
    exit_bid   REAL,
    hold_s     REAL,
    gross      REAL,             -- exit − entry
    fee        REAL,             -- 双边手续费
    net        REAL,
    mfe        REAL,             -- 持有期最大有利偏移
    mae        REAL,             -- 持有期最大不利偏移
    exit_kind  TEXT              -- timeout / window_end
);
CREATE TABLE IF NOT EXISTS events (
    id   INTEGER PRIMARY KEY AUTOINCREMENT,
    ts   INTEGER,
    kind TEXT,
    msg  TEXT
);
"""


class Store:
    def __init__(self, path: Path = DB_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), timeout=30)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(SCHEMA)
        cols = [r[1] for r in self.db.execute("PRAGMA table_info(signals)")]
        if "strategy" not in cols:                      # 老库平滑升级
            self.db.execute("ALTER TABLE signals ADD COLUMN strategy TEXT DEFAULT 'model'")
        self.db.commit()

    # ---------- 写 ----------
    def upsert_market(self, slug: str, cid: str, slot: int, end: int, up: str, down: str) -> None:
        self.db.execute(
            "INSERT INTO markets(slug,condition_id,slot_epoch,end_epoch,up_token,down_token,seen_at)"
            " VALUES(?,?,?,?,?,?,?) ON CONFLICT(slug) DO UPDATE SET end_epoch=excluded.end_epoch",
            (slug, cid, slot, end, up, down, int(time.time())),
        )
        self.db.commit()

    def add_signal(self, rec: dict[str, Any]) -> int | None:
        cur = self.db.execute(
            "INSERT OR IGNORE INTO signals(ts,slug,token_id,outcome,sfo,stc,p,px,bid,ask,spread,"
            "ask_size,bid_size,feats,strategy) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (rec["ts"], rec["slug"], rec["token_id"], rec["outcome"], rec["sfo"], rec["stc"],
             rec["p"], rec["px"], rec["bid"], rec["ask"], rec["spread"], rec["ask_size"],
             rec["bid_size"], json.dumps(rec["feats"], ensure_ascii=False),
             rec.get("strategy", "model")),
        )
        self.db.commit()
        return cur.lastrowid if cur.rowcount else None

    def add_execution(self, sid: int, **kw: Any) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO executions(signal_id,expect_price,latency_ms,fill_ok,fill_price,"
            "fill_ts,slippage,ask_size_at_signal,note) VALUES(?,?,?,?,?,?,?,?,?)",
            (sid, kw["expect_price"], kw["latency_ms"], int(kw["fill_ok"]), kw["fill_price"],
             kw["fill_ts"], kw["slippage"], kw["ask_size_at_signal"], kw.get("note", "")),
        )
        self.db.commit()

    def add_outcome(self, sid: int, **kw: Any) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO outcomes(signal_id,entry_ts,exit_ts,entry,exit_bid,hold_s,gross,"
            "fee,net,mfe,mae,exit_kind) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (sid, kw["entry_ts"], kw["exit_ts"], kw["entry"], kw["exit_bid"], kw["hold_s"],
             kw["gross"], kw["fee"], kw["net"], kw["mfe"], kw["mae"], kw["exit_kind"]),
        )
        self.db.commit()

    def event(self, kind: str, msg: str) -> None:
        self.db.execute("INSERT INTO events(ts,kind,msg) VALUES(?,?,?)",
                        (int(time.time()), kind, msg[:500]))
        self.db.commit()

    # ---------- 读 ----------
    def summary(self) -> dict[str, Any]:
        q = lambda s: self.db.execute(s).fetchall()  # noqa: E731
        n_sig = q("SELECT COUNT(*) FROM signals")[0][0]
        n_fill = q("SELECT COUNT(*) FROM executions WHERE fill_ok=1")[0][0]
        row = q("SELECT COUNT(*),AVG(net),SUM(net),AVG(gross),AVG(fee) FROM outcomes")[0]
        pnl = q("SELECT net FROM outcomes")
        wins = sum(1 for (v,) in pnl if v and v > 0)
        return {
            "signals": n_sig, "filled": n_fill,
            "closed": row[0], "avg_net": row[1], "sum_net": row[2],
            "avg_gross": row[3], "avg_fee": row[4],
            "win_rate": (wins / len(pnl)) if pnl else None,
        }

    def by_strategy(self) -> dict[str, dict[str, Any]]:
        """按策略拆分的表现，用于 A/B 对照。"""
        rows = self.db.execute(
            "SELECT s.strategy, COUNT(DISTINCT s.id), COUNT(o.signal_id),"
            "       AVG(o.net), SUM(o.net),"
            "       SUM(CASE WHEN o.net > 0 THEN 1 ELSE 0 END),"
            "       AVG(o.gross), AVG(o.exit_bid - o.entry)"
            "  FROM signals s LEFT JOIN outcomes o ON o.signal_id = s.id"
            " GROUP BY s.strategy").fetchall()
        out: dict[str, dict[str, Any]] = {}
        for st, n_sig, n_cls, avg_net, sum_net, n_win, avg_gross, avg_px in rows:
            out[st or "model"] = {
                "signals": n_sig, "closed": n_cls,
                "avg_net": avg_net, "sum_net": sum_net,
                "win_rate": (n_win / n_cls) if n_cls else None,
                "avg_gross": avg_gross, "avg_px_move": avg_px,
            }
        return out

    def close(self) -> None:
        self.db.commit()
        self.db.close()
