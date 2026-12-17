"""SQLite 落盘层：市场 / 信号 / 模拟执行 / 结果 / 逐时点路径 / 异常。

旧库在首次打开时做**只增列**迁移：先通过 mode=ro 只读连接做在线备份，再在单个事务里
补齐列/新表/派生字段（可重复执行；已是最新 schema 时不会再产生备份）。
"""
from __future__ import annotations

import json
import os
import sqlite3
import stat
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from common import DB_PATH, now_ms

SCHEMA_VERSION = 3


# ---------------------------------------------------------------- schema
TABLES_SCHEMA = """
CREATE TABLE IF NOT EXISTS markets (
    slug         TEXT PRIMARY KEY,
    condition_id TEXT,
    slot_epoch   INTEGER,
    end_epoch    INTEGER,
    up_token     TEXT,
    down_token   TEXT,
    seen_at      INTEGER,           -- 兼容：unix 秒
    seen_at_ms   INTEGER            -- unix 毫秒
);
CREATE TABLE IF NOT EXISTS signals (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ts            INTEGER,           -- 兼容：unix 秒
    ts_ms         INTEGER,           -- 信号产生时的 unix 毫秒
    slug          TEXT,
    token_id      TEXT,
    outcome       TEXT,              -- Up / Down
    sfo           INTEGER,
    stc           INTEGER,
    p             REAL,
    px            REAL,              -- 该 token 的最近成交价
    bid           REAL,
    ask           REAL,
    spread        REAL,
    ask_size      REAL,
    bid_size      REAL,
    feats         TEXT,              -- 完整特征 JSON
    strategy      TEXT DEFAULT 'model', -- model / momentum_lag
    model_version TEXT,              -- 模型/规则版本
    config_hash   TEXT,              -- 有效运行参数规范化 JSON 的 sha256
    UNIQUE(ts, token_id)
);
CREATE TABLE IF NOT EXISTS executions (
    signal_id           INTEGER PRIMARY KEY,
    expect_price        REAL,        -- 信号时刻的 ask
    latency_ms          REAL,        -- 单调时钟：tick 开始 → 模拟发单（真实耗时，不再是整秒相位）
    fill_ok             INTEGER,     -- 1 成交 / 0 未成交
    fill_price          REAL,
    fill_ts             INTEGER,     -- 兼容：unix 秒
    slippage            REAL,        -- fill_price − expect_price
    ask_size_at_signal  REAL,        -- 下单时刻（信号）的原始最优卖档深度，不再被成交时覆盖
    ask_size_at_fill    REAL,        -- 撮合时刻观察到的最优卖档深度
    bid_size_at_signal  REAL,        -- 下单时刻的原始最优买档深度
    bid_size_at_fill    REAL,        -- 撮合时刻观察到的最优买档深度
    note                TEXT,
    signal_ts_ms        INTEGER,
    submit_ts_ms        INTEGER,
    fill_ts_ms          INTEGER,
    fill_latency_ms     REAL,        -- 单调时钟：模拟发单 → 观察到成交/超时
    latency_source      TEXT         -- monotonic / unmeasured / NULL(旧数据，未知)
);
CREATE TABLE IF NOT EXISTS outcomes (
    signal_id      INTEGER PRIMARY KEY,
    entry_ts       INTEGER,          -- 兼容：unix 秒
    exit_ts        INTEGER,          -- 兼容：unix 秒
    entry          REAL,
    exit_bid       REAL,
    hold_s         REAL,
    gross          REAL,             -- exit − entry
    fee            REAL,             -- fee_entry + fee_exit（两腿分别计费）
    net            REAL,
    mfe            REAL,             -- 持有期最大有利偏移（>=0）
    mae            REAL,             -- 持有期最大不利偏移（<=0）
    exit_kind      TEXT,             -- timeout / window_end（兼容字段）
    entry_ts_ms    INTEGER,
    exit_ts_ms     INTEGER,
    fee_entry      REAL,             -- 0.07 · entry · (1-entry)
    fee_exit       REAL,             -- 0.07 · exit_bid · (1-exit_bid)
    won            INTEGER,          -- net > 0 → 1，否则 0
    settlement_px  REAL,             -- 影子盘平仓结算价（= exit_bid；非链上 redeem 结果）
    exit_reason    TEXT,             -- timeout / window_end；无 bid 时追加 _no_bid
    model_version  TEXT,
    config_hash    TEXT
);
CREATE TABLE IF NOT EXISTS position_path (
    signal_id INTEGER NOT NULL,
    ts_ms     INTEGER NOT NULL,      -- unix 毫秒
    bid       REAL,                  -- 时点最优买价
    ask       REAL,                  -- 时点最优卖价
    p_model   REAL,                  -- 主模型时点概率；规则策略 B 不适用，为 NULL
    px        REAL,                  -- 时点标记价：双边盘口中间价；单边/无盘口时回退成交价或可用报价
    sfo       REAL,                  -- 距市场 slot 开始的秒数（毫秒精度）
    PRIMARY KEY (signal_id, ts_ms)
);
CREATE TABLE IF NOT EXISTS events (
    id    INTEGER PRIMARY KEY AUTOINCREMENT,
    ts    INTEGER,                   -- 兼容：unix 秒
    kind  TEXT,
    msg   TEXT,
    ts_ms INTEGER                    -- unix 毫秒
);
"""

# 旧库只做 ADD COLUMN；全部可空或带默认值，保证已有行不受影响。
ADDITIVE_COLUMNS: dict[str, list[tuple[str, str]]] = {
    "markets": [
        ("seen_at_ms", "INTEGER"),
    ],
    "signals": [
        ("strategy", "TEXT DEFAULT 'model'"),
        ("ts_ms", "INTEGER"),
        ("model_version", "TEXT"),
        ("config_hash", "TEXT"),
    ],
    "executions": [
        ("signal_ts_ms", "INTEGER"),
        ("submit_ts_ms", "INTEGER"),
        ("fill_ts_ms", "INTEGER"),
        ("fill_latency_ms", "REAL"),
        ("latency_source", "TEXT"),
        ("ask_size_at_fill", "REAL"),
        ("bid_size_at_signal", "REAL"),
        ("bid_size_at_fill", "REAL"),
    ],
    "outcomes": [
        ("entry_ts_ms", "INTEGER"),
        ("exit_ts_ms", "INTEGER"),
        ("fee_entry", "REAL"),
        ("fee_exit", "REAL"),
        ("won", "INTEGER"),
        ("settlement_px", "REAL"),
        ("exit_reason", "TEXT"),
        ("model_version", "TEXT"),
        ("config_hash", "TEXT"),
    ],
    "events": [
        ("ts_ms", "INTEGER"),
    ],
}
REQUIRED_TABLES = ("markets", "signals", "executions", "outcomes", "position_path", "events")

INDEX_STATEMENTS = (
    "CREATE INDEX IF NOT EXISTS idx_signals_slug ON signals(slug)",
    "CREATE INDEX IF NOT EXISTS idx_signals_strategy ON signals(strategy)",
    "CREATE INDEX IF NOT EXISTS idx_position_path_ts ON position_path(ts_ms)",
)


# ---------------------------------------------------------------- migration helpers
def _tables(conn: sqlite3.Connection) -> set[str]:
    return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {r[1] for r in conn.execute(f'PRAGMA table_info("{table}")')}


def _inspect_missing(conn: sqlite3.Connection) -> list[str]:
    tables = _tables(conn)
    if not tables:
        return []
    missing: list[str] = []
    for table in REQUIRED_TABLES:
        if table not in tables:
            missing.append(f"create:{table}")
            continue
        have = _columns(conn, table)
        for col, _decl in ADDITIVE_COLUMNS.get(table, []):
            if col not in have:
                missing.append(f"add:{table}.{col}")
    return missing


def connect_readonly(path: Path | str) -> sqlite3.Connection:
    """以 SQLite URI mode=ro 打开源库；迁移前的 schema 检查和备份都走这里。"""
    p = Path(path).resolve()
    return sqlite3.connect(p.as_uri() + "?mode=ro", uri=True, timeout=30)


def pending_migrations(path: Path | str) -> list[str]:
    """只读检查旧库缺哪些表/列；不会创建或修改数据库文件。"""
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return []
    src = connect_readonly(p)
    try:
        return _inspect_missing(src)
    finally:
        src.close()


def _new_backup_path(db_path: Path) -> Path:
    stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    base = f"{db_path.name}.pre_p0_{stamp}"
    cand = db_path.with_name(base + ".bak")
    n = 1
    while cand.exists():
        cand = db_path.with_name(f"{base}_{n}.bak")
        n += 1
    return cand


def read_only_backup(db_path: Path | str, backup_path: Path | str | None = None) -> Path:
    """从只读连接在线备份 SQLite（含 WAL 中已提交的数据），备份文件置只读。

    源库以 mode=ro 打开，绝不通过此函数做 checkpoint/ALTER；目标文件写完并
    integrity_check=ok 后才返回。目标已存在时拒绝覆盖。
    """
    src_path = Path(db_path).resolve()
    if not src_path.exists():
        raise FileNotFoundError(f"待备份数据库不存在：{src_path}")
    dest = Path(backup_path).resolve() if backup_path is not None else _new_backup_path(src_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(f"备份目标已存在，拒绝覆盖：{dest}")

    src = connect_readonly(src_path)
    ok = False
    try:
        dst = sqlite3.connect(str(dest), timeout=30)
        try:
            src.backup(dst)
            # 备份物不依赖 -wal/-shm，便于单独归档或只读校验。
            dst.execute("PRAGMA journal_mode=DELETE")
            dst.commit()
            chk = dst.execute("PRAGMA integrity_check").fetchone()
            if not chk or chk[0] != "ok":
                raise sqlite3.DatabaseError(f"备份完整性校验失败：{chk}")
            ok = True
        finally:
            dst.close()
    finally:
        src.close()
        if not ok:
            try:
                dest.unlink()
            except OSError:
                pass
    try:
        os.chmod(dest, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    except OSError:
        pass
    return dest


class Store:
    def __init__(self, path: Path = DB_PATH) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.backup_path: Path | None = None
        self.migrations_applied: list[str] = []
        self._tx_depth = 0
        self.pending_at_open = pending_migrations(self.path)
        if self.pending_at_open:
            # 必须发生在任何 PRAGMA journal_mode/DDL 写入之前。
            self.backup_path = read_only_backup(self.path)
        self.db = sqlite3.connect(str(self.path), timeout=30)
        try:
            self.db.execute("PRAGMA busy_timeout=30000")
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA synchronous=NORMAL")
            self.db.executescript(TABLES_SCHEMA)
            self._migrate()
        except BaseException:
            self.db.close()
            raise

    def _migrate(self) -> None:
        """幂等迁移：缺什么补什么，旧行派生字段仅在为 NULL 时回填。"""
        applied: list[str] = []
        self.db.execute("BEGIN IMMEDIATE")
        try:
            tables = _tables(self.db)
            for table, specs in ADDITIVE_COLUMNS.items():
                if table not in tables:
                    continue
                have = _columns(self.db, table)
                for col, decl in specs:
                    if col not in have:
                        self.db.execute(f'ALTER TABLE "{table}" ADD COLUMN "{col}" {decl}')
                        applied.append(f"{table}.{col}")

            # 旧数据只有秒级时间戳：回填为整秒的毫秒值，明确是兼容近似而非伪造精度。
            self.db.execute("UPDATE signals SET ts_ms=ts*1000 WHERE ts_ms IS NULL AND ts IS NOT NULL")
            self.db.execute(
                "UPDATE executions SET signal_ts_ms=(SELECT s.ts_ms FROM signals s"
                " WHERE s.id=executions.signal_id)"
                " WHERE signal_ts_ms IS NULL AND EXISTS(SELECT 1 FROM signals s"
                " WHERE s.id=executions.signal_id)")
            self.db.execute(
                "UPDATE executions SET fill_ts_ms=fill_ts*1000"
                " WHERE fill_ts_ms IS NULL AND fill_ts IS NOT NULL")
            self.db.execute(
                "UPDATE outcomes SET entry_ts_ms=entry_ts*1000"
                " WHERE entry_ts_ms IS NULL AND entry_ts IS NOT NULL")
            self.db.execute(
                "UPDATE outcomes SET exit_ts_ms=exit_ts*1000"
                " WHERE exit_ts_ms IS NULL AND exit_ts IS NOT NULL")
            # 以下字段能从旧记录无歧义推导；手续费两腿拆分/模型版本/配置哈希属于旧版未采集，
            # 保持 NULL，绝不在迁移时改写旧 fee/net 或冒造历史元数据。
            self.db.execute(
                "UPDATE outcomes SET settlement_px=exit_bid"
                " WHERE settlement_px IS NULL AND exit_bid IS NOT NULL")
            self.db.execute(
                "UPDATE outcomes SET exit_reason=exit_kind"
                " WHERE exit_reason IS NULL AND exit_kind IS NOT NULL")
            self.db.execute(
                "UPDATE outcomes SET won=CASE WHEN net > 0 THEN 1 ELSE 0 END"
                " WHERE won IS NULL AND net IS NOT NULL")
            self.db.execute(
                "UPDATE markets SET seen_at_ms=seen_at*1000"
                " WHERE seen_at_ms IS NULL AND seen_at IS NOT NULL")
            self.db.execute(
                "UPDATE events SET ts_ms=ts*1000 WHERE ts_ms IS NULL AND ts IS NOT NULL")
            for stmt in INDEX_STATEMENTS:
                self.db.execute(stmt)
            self.db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise
        self.migrations_applied = applied

    # ---------- 事务 ----------
    @contextmanager
    def transaction(self):
        """把一组写操作合成一个事务：异常整体回滚，正常退出统一提交。

        支持嵌套（内层不提交）；单条写方法在事务内不再各自 commit。
        """
        if self._tx_depth == 0:
            self.db.execute("BEGIN IMMEDIATE")
        self._tx_depth += 1
        try:
            yield
        except BaseException:
            self._tx_depth -= 1
            if self._tx_depth == 0:
                self.db.rollback()
            raise
        else:
            self._tx_depth -= 1
            if self._tx_depth == 0:
                self.db.commit()

    def _commit(self) -> None:
        if self._tx_depth == 0:
            self.db.commit()

    # ---------- 写 ----------
    def upsert_market(self, slug: str, cid: str, slot: int, end: int, up: str, down: str) -> None:
        ts_ms = now_ms()
        self.db.execute(
            "INSERT INTO markets(slug,condition_id,slot_epoch,end_epoch,up_token,down_token,"
            "seen_at,seen_at_ms) VALUES(?,?,?,?,?,?,?,?)"
            " ON CONFLICT(slug) DO UPDATE SET end_epoch=excluded.end_epoch",
            (slug, cid, slot, end, up, down, ts_ms // 1000, ts_ms),
        )
        self._commit()

    def add_signal(self, rec: dict[str, Any]) -> int | None:
        ts_ms = rec.get("ts_ms")
        ts = rec.get("ts")
        if ts_ms is None and ts is not None:
            ts_ms = int(ts) * 1000
        if ts is None and ts_ms is not None:
            ts = int(ts_ms) // 1000
        cur = self.db.execute(
            "INSERT OR IGNORE INTO signals(ts,ts_ms,slug,token_id,outcome,sfo,stc,p,px,bid,ask,"
            "spread,ask_size,bid_size,feats,strategy,model_version,config_hash)"
            " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (ts, ts_ms, rec["slug"], rec["token_id"], rec["outcome"], rec["sfo"], rec["stc"],
             rec["p"], rec["px"], rec["bid"], rec["ask"], rec["spread"], rec["ask_size"],
             rec["bid_size"], json.dumps(rec["feats"], ensure_ascii=False),
             rec.get("strategy", "model"), rec.get("model_version"), rec.get("config_hash")),
        )
        self._commit()
        return cur.lastrowid if cur.rowcount else None

    def add_execution(self, sid: int, **kw: Any) -> None:
        fill_ts_ms = kw.get("fill_ts_ms")
        if fill_ts_ms is None and kw.get("fill_ts") is not None:
            fill_ts_ms = int(kw["fill_ts"]) * 1000
        self.db.execute(
            "INSERT OR REPLACE INTO executions(signal_id,expect_price,latency_ms,fill_ok,"
            "fill_price,fill_ts,slippage,ask_size_at_signal,ask_size_at_fill,"
            "bid_size_at_signal,bid_size_at_fill,note,signal_ts_ms,submit_ts_ms,"
            "fill_ts_ms,fill_latency_ms,latency_source) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (sid, kw["expect_price"], kw["latency_ms"], int(kw["fill_ok"]), kw["fill_price"],
             kw["fill_ts"], kw["slippage"], kw.get("ask_size_at_signal"),
             kw.get("ask_size_at_fill"), kw.get("bid_size_at_signal"),
             kw.get("bid_size_at_fill"), kw.get("note", ""),
             kw.get("signal_ts_ms"), kw.get("submit_ts_ms"), fill_ts_ms,
             kw.get("fill_latency_ms"), kw.get("latency_source")),
        )
        self._commit()

    def add_outcome(self, sid: int, **kw: Any) -> None:
        entry_ts, exit_ts = kw["entry_ts"], kw["exit_ts"]
        entry_ts_ms = kw.get("entry_ts_ms")
        exit_ts_ms = kw.get("exit_ts_ms")
        if entry_ts_ms is None and entry_ts is not None:
            entry_ts_ms = int(entry_ts) * 1000
        if exit_ts_ms is None and exit_ts is not None:
            exit_ts_ms = int(exit_ts) * 1000
        net = kw["net"]
        won = kw.get("won")
        if won is None:
            won = int(net > 0)
        self.db.execute(
            "INSERT OR REPLACE INTO outcomes(signal_id,entry_ts,exit_ts,entry,exit_bid,hold_s,"
            "gross,fee,net,mfe,mae,exit_kind,entry_ts_ms,exit_ts_ms,fee_entry,fee_exit,won,"
            "settlement_px,exit_reason,model_version,config_hash)"
            " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (sid, entry_ts, exit_ts, kw["entry"], kw["exit_bid"], kw["hold_s"],
             kw["gross"], kw["fee"], net, kw["mfe"], kw["mae"], kw["exit_kind"],
             entry_ts_ms, exit_ts_ms, kw.get("fee_entry"), kw.get("fee_exit"), int(won),
             kw.get("settlement_px", kw["exit_bid"]), kw.get("exit_reason", kw["exit_kind"]),
             kw.get("model_version"), kw.get("config_hash")),
        )
        self._commit()

    def add_position_path(self, signal_id: int, ts_ms: int, bid: float | None,
                          ask: float | None, p_model: float | None, px: float | None,
                          sfo: float | None) -> None:
        """落一个持仓时点；同一 (signal_id, ts_ms) 重放时幂等覆盖。"""
        self.db.execute(
            "INSERT INTO position_path(signal_id,ts_ms,bid,ask,p_model,px,sfo)"
            " VALUES(?,?,?,?,?,?,?) ON CONFLICT(signal_id,ts_ms) DO UPDATE SET"
            " bid=excluded.bid,ask=excluded.ask,p_model=excluded.p_model,"
            " px=excluded.px,sfo=excluded.sfo",
            (int(signal_id), int(ts_ms), bid, ask, p_model, px, sfo),
        )
        self._commit()

    def event(self, kind: str, msg: str) -> None:
        ts_ms = now_ms()
        self.db.execute("INSERT INTO events(ts,ts_ms,kind,msg) VALUES(?,?,?,?)",
                        (ts_ms // 1000, ts_ms, kind, msg[:500]))
        self._commit()

    # ---------- 读 ----------
    def summary(self) -> dict[str, Any]:
        q = lambda s: self.db.execute(s).fetchall()  # noqa: E731
        n_sig = q("SELECT COUNT(*) FROM signals")[0][0]
        n_fill = q("SELECT COUNT(*) FROM executions WHERE fill_ok=1")[0][0]
        row = q("SELECT COUNT(*),AVG(net),SUM(net),AVG(gross),AVG(fee),COUNT(net) FROM outcomes")[0]
        pnl = q("SELECT net FROM outcomes")
        vals = [v for (v,) in pnl if v is not None]
        wins = sum(1 for v in vals if v > 0)
        return {
            "signals": n_sig, "filled": n_fill,
            "closed": row[0], "avg_net": row[1], "sum_net": row[2],
            "avg_gross": row[3], "avg_fee": row[4],
            "n_net": row[5],
            "win_rate": (wins / len(vals)) if vals else None,
        }

    def by_strategy(self) -> dict[str, dict[str, Any]]:
        """按策略拆分的表现，用于 A/B 对照。"""
        rows = self.db.execute(
            "SELECT s.strategy, COUNT(DISTINCT s.id), COUNT(o.signal_id),"
            "       COUNT(o.net), AVG(o.net), SUM(o.net),"
            "       SUM(CASE WHEN o.net > 0 THEN 1 ELSE 0 END),"
            "       AVG(o.gross), AVG(o.exit_bid - o.entry)"
            "  FROM signals s LEFT JOIN outcomes o ON o.signal_id = s.id"
            " GROUP BY s.strategy").fetchall()
        out: dict[str, dict[str, Any]] = {}
        for st, n_sig, n_cls, n_net, avg_net, sum_net, n_win, avg_gross, avg_px in rows:
            out[st or "model"] = {
                "signals": n_sig, "closed": n_cls,
                "avg_net": avg_net, "sum_net": sum_net,
                "n_net": n_net,
                "win_rate": (n_win / n_net) if n_net else None,
                "avg_gross": avg_gross, "avg_px": avg_px,
            }
        return out

    def orphan_fills(self) -> list[dict[str, Any]]:
        """已模拟成交（fill_ok=1）但没有 outcomes 的孤儿单；只报告，不伪造结算。"""
        rows = self.db.execute(
            "SELECT e.signal_id, s.strategy, s.token_id, e.fill_price, e.fill_ts_ms"
            "  FROM executions e"
            "  LEFT JOIN outcomes o ON o.signal_id = e.signal_id"
            "  LEFT JOIN signals s ON s.id = e.signal_id"
            " WHERE e.fill_ok = 1 AND o.signal_id IS NULL"
            " ORDER BY e.signal_id").fetchall()
        return [{"signal_id": r[0], "strategy": r[1], "token_id": r[2],
                 "fill_price": r[3], "fill_ts_ms": r[4]} for r in rows]

    def close(self) -> None:
        self.db.commit()
        self.db.close()
