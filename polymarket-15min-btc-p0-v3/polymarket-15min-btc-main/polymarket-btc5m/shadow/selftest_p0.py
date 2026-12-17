"""影子盘 P0 遥测离线验收（不联网、不发单；只在临时目录复制/新建数据库）。

覆盖：
  A. 全新库 / 零字节库直接建 v2 schema，不产生备份；
  B. 旧库只读在线备份 → 加列/建表/兼容回填 → 二次打开幂等，原库与旧字段不变；
  C. 活跃 WAL 中尚未 checkpoint 的提交也进入只读备份；
  D. 主模型逐腿手续费、方向性 MFE/MAE、无 bid 回退、逐时点 position_path；
  E. 毫秒时间戳 + time.monotonic 延迟（与墙钟相位无关）；
  F. 模块级 WS 处理器可在没有 `_book` 私有方法的最小桩对象上处理 book/price_change。

    python selftest_p0.py
"""
from __future__ import annotations

import os

os.environ["SHADOW_NO_FILE_LOG"] = "1"

import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import sqlite3  # noqa: E402
import stat  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from unittest.mock import patch  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import common  # noqa: E402
import daemon  # noqa: E402
from common import config_fingerprint, mark_price  # noqa: E402
from live import Book, Market, Tape  # noqa: E402
from store import (SCHEMA_VERSION, Store, connect_readonly, pending_migrations,  # noqa: E402
                   read_only_backup)

SLOT, END = 1_000_000, 1_000_300
UP, DOWN = "tok_up", "tok_down"
QTY, EDGE = 50.0, 0.02
META = {"feats": ["px"], "p_thr_95": 0.70, "model_version": "selftest_model_v1"}

# 仓库不携带真实 shadow.db，因此自检在临时目录里现造一个最小 schema v1 库；
# 机器上若正好有真实旧库（HERE/shadow.db 或 data_source_probe/shadow/*.db），也会一并跑迁移用例。
LEGACY_V1_SCHEMA = """
CREATE TABLE markets (
    slug TEXT PRIMARY KEY, condition_id TEXT, slot_epoch INTEGER, end_epoch INTEGER,
    up_token TEXT, down_token TEXT, seen_at INTEGER
);
CREATE TABLE signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts INTEGER, slug TEXT, token_id TEXT,
    outcome TEXT, sfo INTEGER, stc INTEGER, p REAL, px REAL, bid REAL, ask REAL,
    spread REAL, ask_size REAL, bid_size REAL, feats TEXT,
    strategy TEXT DEFAULT 'model', UNIQUE(ts, token_id)
);
CREATE INDEX idx_signals_slug ON signals(slug);
CREATE TABLE executions (
    signal_id INTEGER PRIMARY KEY, expect_price REAL, latency_ms REAL, fill_ok INTEGER,
    fill_price REAL, fill_ts INTEGER, slippage REAL, ask_size_at_signal REAL, note TEXT
);
CREATE TABLE outcomes (
    signal_id INTEGER PRIMARY KEY, entry_ts INTEGER, exit_ts INTEGER, entry REAL,
    exit_bid REAL, hold_s REAL, gross REAL, fee REAL, net REAL, mfe REAL, mae REAL,
    exit_kind TEXT
);
CREATE TABLE events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts INTEGER, kind TEXT, msg TEXT
);
"""


def make_legacy_fixture(path: Path) -> Path:
    """生成一个最小 schema v1 库（含每个表的一行旧数据），用作迁移自检夹具。"""
    con = sqlite3.connect(str(path))
    try:
        con.executescript(LEGACY_V1_SCHEMA)
        con.execute(
            "INSERT INTO markets(slug,condition_id,slot_epoch,end_epoch,up_token,down_token,seen_at)"
            " VALUES(?,?,?,?,?,?,?)",
            (f"btc-updown-5m-{SLOT}", "cid-legacy", SLOT, END, UP, DOWN, SLOT + 5))
        con.execute(
            "INSERT INTO signals(ts,slug,token_id,outcome,sfo,stc,p,px,bid,ask,spread,"
            "ask_size,bid_size,feats,strategy) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (SLOT + 60, f"btc-updown-5m-{SLOT}", UP, "Up", 60, 240, 0.62, 0.62, 0.61,
             0.63, 0.02, 100, 100, json.dumps({"px": 0.62}), "model"))
        con.execute(
            "INSERT INTO executions(signal_id,expect_price,latency_ms,fill_ok,fill_price,"
            "fill_ts,slippage,ask_size_at_signal,note) VALUES(?,?,?,?,?,?,?,?,?)",
            (1, 0.63, 2.0, 1, 0.63, SLOT + 62, 0.0, 100, "legacy"))
        con.execute(
            "INSERT INTO outcomes(signal_id,entry_ts,exit_ts,entry,exit_bid,hold_s,gross,"
            "fee,net,mfe,mae,exit_kind) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (1, SLOT + 62, SLOT + 122, 0.63, 0.60, 60.0, -0.03, 0.0306, -0.0606, 0.02,
             -0.05, "timeout"))
        con.execute("INSERT INTO events(ts,kind,msg) VALUES(?,?,?)",
                    (SLOT + 1, "legacy_event", "fixture"))
        con.commit()
    finally:
        con.close()
    return path


class DummyModel:
    def __init__(self, p: float) -> None:
        self.p = p

    def predict_proba(self, _x):
        return daemon.np.array([[1.0 - self.p, self.p]], dtype=float)


def make_market() -> Market:
    return Market(slug=f"btc-updown-5m-{SLOT}", condition_id="cid-test", slot_epoch=SLOT,
                  end_epoch=END, tokens=[UP, DOWN], outcomes=["Up", "Down"])


def make_engine(db: Path, p: float = 0.8) -> tuple[daemon.Engine, Store]:
    store = Store(db)
    engine = daemon.Engine(DummyModel(p), dict(META), store, {}, Tape(), qty=QTY, edge_min=EDGE)
    engine.market = make_market()
    return engine, store


def set_book(engine: daemon.Engine, bid: float, ask: float, size: float = 200.0) -> None:
    book = engine.books.get(UP)
    if book is None:
        book = engine.books.setdefault(UP, Book())
    book.apply_book([{"price": bid, "size": size}], [{"price": ask, "size": size}])
    # P0：行情新鲜度以 Book.last_evt_ms 判断；测试里用墙钟“刚刚更新”
    # （合成 tick_ms 是 1970 年量级，差值≤0 仍视为新鲜）。
    book.last_evt_ms = daemon.wall_ms()


def snapshot_db(path: Path) -> dict[str, dict]:
    """逻辑快照：所有业务表的旧/当前列与按 rowid 排序的原始行。"""
    con = connect_readonly(path)
    try:
        tables = [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
            " AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        out = {}
        for table in tables:
            cols = [r[1] for r in con.execute(f'PRAGMA table_info("{table}")')]
            rows = [tuple(r) for r in con.execute(f'SELECT * FROM "{table}" ORDER BY rowid')]
            out[table] = {"cols": cols, "rows": rows}
        return out
    finally:
        con.close()


def dict_rows(path: Path, table: str) -> list[dict]:
    con = connect_readonly(path)
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute(f'SELECT * FROM "{table}"')]
    finally:
        con.close()


def one(path: Path, sql: str, args: tuple = ()):
    con = connect_readonly(path)
    try:
        return con.execute(sql, args).fetchone()
    finally:
        con.close()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def copy_db(src: Path, dst: Path) -> None:
    """用 SQLite 在线备份复制一个一致快照作为测试夹具（不会修改源库）。"""
    src_con = connect_readonly(src)
    dst_con = sqlite3.connect(str(dst))
    try:
        src_con.backup(dst_con)
    finally:
        dst_con.close()
        src_con.close()


def cleanup(path: Path) -> None:
    for p in sorted(path.rglob("*"), key=lambda x: len(x.parts), reverse=True):
        try:
            os.chmod(p, stat.S_IRUSR | stat.S_IWUSR | (stat.S_IXUSR if p.is_dir() else 0))
        except OSError:
            pass
    try:
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
    except OSError:
        pass
    shutil.rmtree(path, ignore_errors=True)


# ---------------------------------------------------------------- A. fresh db
def test_fresh(root: Path) -> None:
    print("[A] 全新库 / 零字节库直接建 v2，不需要迁移或备份")
    for name in ("brand_new.db", "zero_byte.db"):
        db = root / name
        if name == "zero_byte.db":
            db.touch()
        st = Store(db)
        assert st.pending_at_open == [] and st.backup_path is None and st.migrations_applied == []
        assert one(db, "PRAGMA user_version")[0] == SCHEMA_VERSION
        tables = set(one(db, "SELECT group_concat(name) FROM sqlite_master"
                            " WHERE type='table'")[0].split(","))
        assert {"markets", "signals", "executions", "outcomes", "position_path", "events"} <= tables
        st.upsert_market("fresh-slug", "cid", SLOT, END, UP, DOWN)
        st.event("selftest", "fresh")
        st.close()
        market = dict_rows(db, "markets")[0]
        event = dict_rows(db, "events")[0]
        assert market["seen_at_ms"] is not None and event["ts_ms"] is not None
        assert list(root.glob(name + ".pre_p0_*.bak")) == []
        st2 = Store(db)
        assert st2.backup_path is None and st2.pending_at_open == [] and st2.migrations_applied == []
        st2.close()
        print(f"  PASS {name}：schema v{SCHEMA_VERSION}，无备份，二次打开幂等")
    print("  PASS 全新库")


# ---------------------------------------------------------------- B. legacy migrations
def test_legacy(root: Path, label: str, legacy: Path, inject_signal: bool = False,
                report_check: bool = False) -> dict:
    d = root / label
    d.mkdir()
    db = d / legacy.name
    copy_db(legacy, db)
    if inject_signal:
        con = sqlite3.connect(str(db))
        cols = [r[1] for r in con.execute("PRAGMA table_info(signals)")]
        assert "strategy" not in cols, "夹具应来自尚未带 strategy 列的旧库"
        con.execute(
            "INSERT INTO signals(ts,slug,token_id,outcome,sfo,stc,p,px,bid,ask,spread,"
            "ask_size,bid_size,feats) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (SLOT + 30, "legacy-no-strategy", UP, "Up", 30, 270, 0.62, 0.62, 0.61, 0.63,
             0.02, 100, 100, json.dumps({"px": 0.62})))
        con.commit()
        con.close()

    src_hash, src_mtime = sha256(legacy), legacy.stat().st_mtime_ns
    before = snapshot_db(db)
    missing = pending_migrations(db)
    assert missing, "旧库应被识别出缺列/缺表"
    if inject_signal:
        assert "strategy" not in before["signals"]["cols"]

    st = Store(db)
    backup = st.backup_path
    assert backup is not None and backup.exists(), "旧库首次迁移前必须备份"
    assert backup.name.startswith(db.name + ".pre_p0_") and backup.suffix == ".bak"
    assert st.pending_at_open == missing and st.migrations_applied, (missing, st.migrations_applied)
    assert sha256(legacy) == src_hash and legacy.stat().st_mtime_ns == src_mtime, "源库被改动"

    # 1) 备份是迁移前完整快照，字节只读；不是迁移后的库。
    assert snapshot_db(backup) == before, "备份内容与迁移前不一致"
    assert stat.S_IMODE(backup.stat().st_mode) & 0o222 == 0, oct(backup.stat().st_mode)
    bak_hash = sha256(backup)
    try:
        read_only_backup(db, backup)
        raise AssertionError("备份接口不应覆盖已有备份")
    except FileExistsError:
        pass
    assert sha256(backup) == bak_hash
    st.close()

    # 2) 迁移后旧列/旧行逐个不变；新表/新列存在，版本为 2。
    after = snapshot_db(db)
    for table, old in before.items():
        assert table in after, table
        new_cols = after[table]["cols"]
        projected = [tuple(row[new_cols.index(c)] for c in old["cols"]) for row in after[table]["rows"]]
        assert projected == old["rows"], f"旧数据 {table} 被改写"
    assert "position_path" in after and after["position_path"]["rows"] == []
    ver = one(db, "PRAGMA user_version")[0]
    assert ver == SCHEMA_VERSION, ver
    old_sig = set(before["signals"]["cols"])
    old_ex = set(before["executions"]["cols"])
    old_out = set(before["outcomes"]["cols"])
    signals = dict_rows(db, "signals")
    sig_by_id = {r["id"]: r for r in signals}
    for row in signals:
        if row["ts"] is not None:
            assert row["ts_ms"] == int(row["ts"]) * 1000
        if "strategy" not in old_sig:
            assert row["strategy"] == "model", "补 strategy 列后旧信号应回填为 model"
        if "model_version" not in old_sig:
            assert row["model_version"] is None and row["config_hash"] is None
    if inject_signal:
        injected = [r for r in signals if r["slug"] == "legacy-no-strategy"]
        assert len(injected) == 1 and injected[0]["strategy"] == "model"
    for row in dict_rows(db, "executions"):
        if row["fill_ts"] is not None:
            assert row["fill_ts_ms"] == int(row["fill_ts"]) * 1000
        else:
            assert row["fill_ts_ms"] is None
        sig = sig_by_id.get(row["signal_id"])
        if sig is not None and sig["ts_ms"] is not None:
            assert row["signal_ts_ms"] == sig["ts_ms"], row
        if "latency_source" not in old_ex:
            assert row["latency_source"] is None, "旧延迟来源未知，不能伪标 monotonic"
            assert row["fill_latency_ms"] is None and row["submit_ts_ms"] is None
    for row in dict_rows(db, "outcomes"):
        if row["entry_ts"] is not None:
            assert row["entry_ts_ms"] == int(row["entry_ts"]) * 1000
        if row["exit_ts"] is not None:
            assert row["exit_ts_ms"] == int(row["exit_ts"]) * 1000
        if row["exit_bid"] is not None:
            assert row["settlement_px"] == row["exit_bid"]
        if row["exit_kind"] is not None:
            assert row["exit_reason"] == row["exit_kind"]
        if row["net"] is not None:
            assert row["won"] == int(row["net"] > 0)
        if "fee_entry" not in old_out:
            assert row["fee_entry"] is None and row["fee_exit"] is None, "旧费不能伪造逐腿拆分"
        if "model_version" not in old_out:
            assert row["model_version"] is None and row["config_hash"] is None
    for row in dict_rows(db, "markets"):
        if row["seen_at"] is not None:
            assert row["seen_at_ms"] == int(row["seen_at"]) * 1000
    for row in dict_rows(db, "events"):
        if row["ts"] is not None:
            assert row["ts_ms"] == int(row["ts"]) * 1000
    idx = set(one(db, "SELECT group_concat(name) FROM sqlite_master"
                     " WHERE type='index'")[0].split(","))
    assert {"idx_signals_slug", "idx_signals_strategy", "idx_position_path_ts"} <= idx

    # 3) 二次打开：不触发迁移、不再备份，数据与迁移前备份保持原样。
    backups = sorted(d.glob(db.name + ".pre_p0_*.bak"))
    assert backups == [backup]
    st2 = Store(db)
    assert st2.pending_at_open == [] and st2.backup_path is None and st2.migrations_applied == []
    st2.close()
    assert sorted(d.glob(db.name + ".pre_p0_*.bak")) == [backup]
    assert sha256(backup) == bak_hash and snapshot_db(backup) == before
    assert snapshot_db(db) == after, "幂等二次打开改写了已迁移库"
    assert pending_migrations(db) == []
    assert sha256(legacy) == src_hash and legacy.stat().st_mtime_ns == src_mtime

    if report_check:
        cp = subprocess.run([sys.executable, str(HERE / "report_shadow.py"), str(db)],
                            capture_output=True, text=True, encoding="utf-8", timeout=30, check=True)
        assert f"schema v{SCHEMA_VERSION}" in cp.stdout
        assert "position_path" in cp.stdout and "模型版本" in cp.stdout
        assert "孤儿成交" in cp.stdout and "NULL 计数" in cp.stdout
        old = subprocess.run([sys.executable, str(HERE / "report_shadow.py"), str(backup)],
                             capture_output=True, text=True, encoding="utf-8", timeout=30, check=True)
        assert "schema v0" in old.stdout and "只读报告不会迁移" in old.stdout
    print(f"  PASS {label}：缺 {len(missing)} 项 → v{SCHEMA_VERSION}，旧数据保持不变；"
          f"备份 {backup.name} ({stat.S_IMODE(backup.stat().st_mode):o})；二次打开无备份")
    return {"db": db, "backup": backup, "before": before}


# ---------------------------------------------------------------- C. active WAL
def test_wal(root: Path, legacy: Path, legacy_before: dict) -> None:
    d = root / "wal_active"
    d.mkdir()
    db = d / "wal_legacy.db"
    copy_db(legacy, db)
    writer = sqlite3.connect(str(db))
    try:
        assert writer.execute("PRAGMA journal_mode=WAL").fetchone()[0].lower() == "wal"
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("PRAGMA busy_timeout=30000")
        writer.execute("INSERT INTO events(ts,kind,msg) VALUES(?,?,?)",
                       (SLOT + 7, "wal_active", "UNCHECKPOINTED_MARKER"))
        writer.commit()
        wal = Path(str(db) + "-wal")
        assert wal.exists() and wal.stat().st_size > 0, "测试未形成活跃 WAL"
        main_before = snapshot_db(db)
        assert any(r.get("msg") == "UNCHECKPOINTED_MARKER" for r in dict_rows(db, "events"))
        assert pending_migrations(db)

        st = Store(db)               # writer 仍保持打开、未 checkpoint
        backup = st.backup_path
        assert backup is not None and backup.exists()
        st.close()
        events = dict_rows(backup, "events")
        assert any(r["msg"] == "UNCHECKPOINTED_MARKER" for r in events), "备份漏掉 WAL 已提交行"
        assert one(backup, "PRAGMA journal_mode")[0].lower() == "delete"
        assert one(backup, "PRAGMA integrity_check")[0] == "ok"
        assert stat.S_IMODE(backup.stat().st_mode) & 0o222 == 0
        # 旧的业务行（含 WAL 之前的）仍完整；新增的未 checkpoint 行也进入备份。
        old_events = dict_rows(legacy, "events")
        assert len(events) == len(main_before["events"]["rows"])
        assert len(events) == len(old_events) + 1
    finally:
        writer.close()
    print(f"  PASS 活跃 WAL（{wal.stat().st_size if wal.exists() else '已合并'} bytes 曾未 checkpoint）："
          f"已提交行进入只读备份，备份可独立打开、journal=DELETE")


# ---------------------------------------------------------------- D/E. Engine telemetry
def test_engine(root: Path) -> None:
    print("[D/E] 主模型：逐腿手续费、MFE/MAE、无 bid 回退、路径、毫秒与单调延迟")
    common.MODEL_ENTRY_ENABLED = True  # 本测试验证主模型遥测；默认值由 test_p0_guards 验证为暂停
    db = root / "engine.db"
    engine, store = make_engine(db, p=0.8)
    tape = engine.tape
    for i, s in enumerate((SLOT, SLOT + 30, SLOT + 50, SLOT + 55, SLOT + 60)):
        tape.add(UP, s, "BUY", 0.50, 100.0, key=f"seed-{i}")
    engine.books[UP] = Book()
    set_book(engine, 0.54, 0.55)
    t0 = (SLOT + 60) * 1000
    # 用固定单调时钟对证明 latency 只由单调时钟差值决定，和墙钟/NTP/整秒相位无关。
    with patch.object(daemon, "mono_ns", side_effect=[1_000_000_000, 1_012_345_000]):
        engine.tick(SLOT + 60, tick_ms=t0)
    assert engine.n_sig == 1 and len(engine.pending) == 1
    sid = next(iter(engine.pending))
    pending = engine.pending[sid]
    assert pending.latency_ms == 12.345, pending.latency_ms
    sig = dict_rows(db, "signals")[0]
    expected_cfg = config_fingerprint("model", meta=META, qty=QTY, edge_min=EDGE, p_thr=0.70)
    assert sig["ts"] == SLOT + 60 and sig["ts_ms"] == t0, "信号秒级兼容 + 毫秒时间戳"
    assert sig["strategy"] == "model" and sig["model_version"] == "selftest_model_v1", sig
    assert sig["config_hash"] == expected_cfg == engine.config_hash, sig
    ex0 = dict_rows(db, "executions")[0]
    assert ex0["fill_ok"] == 0 and ex0["latency_ms"] == 12.345 and ex0["fill_ts_ms"] is None
    assert ex0["signal_ts_ms"] == ex0["submit_ts_ms"] == t0 and ex0["latency_source"] == "monotonic"
    assert ex0["fill_latency_ms"] is None
    assert engine.store.db.execute("SELECT COUNT(*) FROM position_path").fetchone()[0] == 0

    # 下一 tick 成交（ask 仍 0.55），随后 bid 有利 .60、不利 .48，60 秒后 .58 平仓。
    pending.submit_mono_ns = daemon.mono_ns()   # 仅测试：恢复被 mock 的提交时钟原点，之后全走真实时钟
    set_book(engine, 0.53, 0.55)
    engine.tick(SLOT + 61, tick_ms=(SLOT + 61) * 1000)
    assert len(engine.positions) == 1 and not engine.pending and engine.n_fill == 1
    for offset, bid, ask in ((62, 0.60, 0.62), (63, 0.48, 0.50)):
        set_book(engine, bid, ask)
        engine.tick(SLOT + offset, tick_ms=(SLOT + offset) * 1000)
        assert engine.n_closed == 0
    set_book(engine, 0.58, 0.95)               # 宽 ask 防止结算后同 tick 再入场
    engine.tick(SLOT + 121, tick_ms=(SLOT + 121) * 1000)
    assert engine.n_closed == 1 and engine.n_sig == 1 and not engine.positions

    ex = dict_rows(db, "executions")[0]
    assert ex["fill_ok"] == 1 and ex["fill_price"] == 0.55 and ex["slippage"] == 0.0, ex
    assert ex["latency_ms"] == 12.345 and ex["signal_ts_ms"] == ex["submit_ts_ms"] == t0
    assert ex["fill_ts_ms"] == (SLOT + 61) * 1000 and ex["latency_source"] == "monotonic"
    assert ex["fill_latency_ms"] is not None and math.isfinite(ex["fill_latency_ms"])
    assert 0 <= ex["fill_latency_ms"] < 60_000, ex["fill_latency_ms"]
    assert ex["fill_ts"] == SLOT + 61 and ex["note"] == "filled", ex

    out = dict_rows(db, "outcomes")[0]
    fe = round(0.07 * 0.55 * (1 - 0.55), 6)
    fx = round(0.07 * 0.58 * (1 - 0.58), 6)
    assert out["fee_entry"] == fe == 0.017325 and out["fee_exit"] == fx == 0.017052, out
    assert out["fee_entry"] != out["fee_exit"] and out["fee"] == round(fe + fx, 6) == 0.034377
    assert out["gross"] == 0.03 and out["net"] == -0.004377, out
    assert out["mfe"] == 0.05 and out["mae"] == -0.07, out
    assert out["won"] == 0 and out["settlement_px"] == 0.58 and out["exit_reason"] == "timeout"
    assert (out["entry_ts"], out["exit_ts"], out["hold_s"]) == (SLOT + 61, SLOT + 121, 60)
    assert out["entry_ts_ms"] == (SLOT + 61) * 1000 and out["exit_ts_ms"] == (SLOT + 121) * 1000
    assert out["model_version"] == sig["model_version"] == "selftest_model_v1"
    assert out["config_hash"] == sig["config_hash"] == expected_cfg
    paths = [tuple(r) for r in store.db.execute(
        "SELECT ts_ms,bid,ask,p_model,px,sfo FROM position_path WHERE signal_id=? ORDER BY ts_ms", (sid,))]
    expected_paths = [
        ((SLOT + 61) * 1000, 0.53, 0.55, 0.8, 0.54, 61.0),
        ((SLOT + 62) * 1000, 0.60, 0.62, 0.8, 0.61, 62.0),
        ((SLOT + 63) * 1000, 0.48, 0.50, 0.8, 0.49, 63.0),
        ((SLOT + 121) * 1000, 0.58, 0.95, 0.8, 0.765, 121.0),
    ]
    # 入场 tick 在 fill 前没有持仓；fill 时记一次，同一 tick 的 _close_due 不重复记。
    assert len(paths) == 4, paths
    assert all(abs(a - b) < 1e-9 for p, e in zip(paths, expected_paths) for a, b in zip(p[1:], e[1:]))
    assert [p[0] for p in paths] == [e[0] for e in expected_paths], paths
    assert all(p[3] == 0.8 for p in paths), "主模型路径必须带当时用于决策的 p_model"
    store.close()

    # mark_price 单边回退 / 无盘口 NULL。
    assert mark_price(0.50, 0.70) == 0.60 and mark_price(0.50, None) == 0.50
    assert mark_price(None, 0.70) == 0.70 and mark_price(None, None) is None

    # 无 bid：两个哨兵必须是 None，结算回退 entry-TICK，MFE/MAE 为 0 而不是 -entry。
    db2 = root / "nobid.db"
    engine2, store2 = make_engine(db2)
    sid2 = store2.add_signal({
        "ts": SLOT + 40, "ts_ms": (SLOT + 40) * 1000, "slug": "nobid-test", "token_id": DOWN,
        "outcome": "Down", "sfo": 40, "stc": 260, "p": 0.9, "px": 0.5, "bid": 0.49, "ask": 0.51,
        "spread": 0.02, "ask_size": 100.0, "bid_size": 100.0, "feats": {"px": 0.5},
        "strategy": "model", "model_version": engine2.model_version, "config_hash": engine2.config_hash})
    assert sid2 is not None
    pos = daemon.Position(sid=sid2, token=DOWN, outcome="Down", entry=0.60,
                          entry_ts=SLOT + 40, qty=QTY, p_model=0.9, entry_ms=(SLOT + 40) * 1000)
    assert pos.bid_best is None and pos.bid_worst is None, "Position MFE/MAE 初值必须为 None"
    engine2.positions[sid2] = pos
    engine2.books[DOWN] = Book()               # 无 bid / 无 ask
    engine2._close_due(SLOT + 100, tick_ms=(SLOT + 100) * 1000)
    assert not engine2.positions and engine2.n_closed == 1
    out2 = dict_rows(db2, "outcomes")[0]
    f2e = round(0.07 * 0.60 * 0.40, 6)
    f2x = round(0.07 * 0.59 * 0.41, 6)
    assert out2["mfe"] == 0.0 and out2["mae"] == 0.0, out2
    assert out2["exit_bid"] == out2["settlement_px"] == 0.59
    assert out2["exit_kind"] == "timeout" and out2["exit_reason"] == "timeout_no_bid"
    assert out2["fee_entry"] == f2e == 0.0168 and out2["fee_exit"] == f2x == 0.016933
    assert out2["fee"] == round(f2e + f2x, 6) == 0.033733 and out2["net"] == -0.043733
    assert out2["won"] == 0 and out2["gross"] == -0.01
    p2 = tuple(store2.db.execute("SELECT ts_ms,bid,ask,p_model,px,sfo FROM position_path").fetchone())
    assert p2 == ((SLOT + 100) * 1000, None, None, 0.9, None, 100.0), p2
    # 同一时点重放幂等覆盖，不新增行。
    store2.add_position_path(sid2, p2[0], None, None, 0.9, None, 100.0)
    assert one(db2, "SELECT COUNT(*) FROM position_path")[0] == 1
    store2.close()

    # 策略 B 的路径/身份/ms 断言在 selftest_lag.py 中另跑；这里仅验证哈希稳定。
    assert config_fingerprint("momentum_lag", qty=50.0) == config_fingerprint("momentum_lag", qty=50.0)
    print("  PASS 主模型：entry fee=0.017325 / exit fee=0.017052 / net=-0.004377 / won=0；"
          "MFE=+0.05 / MAE=-0.07；path=4 点（fill tick 去重）")
    print("  PASS 无 bid：MFE=MAE=0，exit=0.59，timeout_no_bid，逐腿费 0.0168/0.016933，path NULL 安全")
    print("  PASS latency=12.345ms 来自注入的单调时钟差值；fill_latency 使用真实单调时钟")


# ---------------------------------------------------------------- G. P0 guards
def test_p0_guards(root: Path) -> None:
    print("[G] P0 守卫：按 signal_id 存仓、同 token 取消、陈旧盘口禁撮合、无 ask deadline、"
          "at_signal/at_fill 深度分离、孤儿单")
    common.MODEL_ENTRY_ENABLED = True
    db = root / "p0_guards.db"
    engine, store = make_engine(db, p=0.8)
    t0 = (SLOT + 70) * 1000

    def add_pending(sid: int, token: str, ask: float, size_ask: float, size_bid: float,
                    ts_ms: int) -> None:
        engine.pending[sid] = daemon.Pending(
            sid, token, ask, time.time() + 2.0, 1.0,
            submit_mono_ns=daemon.mono_ns(), signal_ts_ms=ts_ms, p_model=0.8,
            ask_size_at_signal=size_ask, bid_size_at_signal=size_bid,
            deadline_ms=ts_ms + 2000)

    # 1) 同 token 两个 pending：先填一个，第二个明确取消，不覆盖旧仓。
    s1 = store.add_signal({
        "ts": SLOT + 70, "ts_ms": t0, "slug": "p0-dup", "token_id": UP, "outcome": "Up",
        "sfo": 70, "stc": 230, "p": 0.8, "px": 0.5, "bid": 0.54, "ask": 0.55,
        "spread": 0.01, "ask_size": 200.0, "bid_size": 200.0, "feats": {"px": 0.5},
        "strategy": "model", "model_version": engine.model_version,
        "config_hash": engine.config_hash})
    s2 = store.add_signal({
        "ts": SLOT + 71, "ts_ms": t0 + 1000, "slug": "p0-dup", "token_id": UP,
        "outcome": "Up", "sfo": 71, "stc": 229, "p": 0.8, "px": 0.5, "bid": 0.54,
        "ask": 0.55, "spread": 0.01, "ask_size": 200.0, "bid_size": 200.0,
        "feats": {"px": 0.5}, "strategy": "model", "model_version": engine.model_version,
        "config_hash": engine.config_hash})
    assert s1 and s2 and s1 != s2
    add_pending(s1, UP, 0.55, 200.0, 200.0, t0)
    add_pending(s2, UP, 0.55, 120.0, 130.0, t0 + 1000)
    set_book(engine, 0.54, 0.55, 200.0)
    engine._check_pending(SLOT + 72, tick_ms=t0 + 2000)
    assert len(engine.positions) == 1 and s1 in engine.positions
    assert not engine.pending
    ex1 = dict_rows(db, "executions")
    by_sid = {r["signal_id"]: r for r in ex1}
    assert by_sid[s1]["fill_ok"] == 1 and by_sid[s1]["note"] == "filled"
    assert by_sid[s2]["fill_ok"] == 0 and by_sid[s2]["note"] == "cancelled_duplicate_token"
    assert by_sid[s2]["ask_size_at_signal"] == 120.0 and by_sid[s2]["ask_size_at_fill"] == 200.0
    orphans = store.orphan_fills()
    assert [o["signal_id"] for o in orphans] == [s1], orphans

    # 2) 陈旧盘口禁止撮合：到期后标 missed_2s_stale。
    engine.positions.clear()
    db_stale = root / "p0_stale.db"
    engine_s, store_s = make_engine(db_stale, p=0.8)
    s3 = store_s.add_signal({
        "ts": SLOT + 80, "ts_ms": (SLOT + 80) * 1000, "slug": "p0-stale", "token_id": UP,
        "outcome": "Up", "sfo": 80, "stc": 220, "p": 0.8, "px": 0.5, "bid": 0.54,
        "ask": 0.55, "spread": 0.01, "ask_size": 200.0, "bid_size": 200.0,
        "feats": {"px": 0.5}, "strategy": "model", "model_version": engine_s.model_version,
        "config_hash": engine_s.config_hash})
    assert s3
    engine_s.pending[s3] = daemon.Pending(
        s3, UP, 0.55, time.time() + 2.0, 1.0, submit_mono_ns=daemon.mono_ns(),
        signal_ts_ms=(SLOT + 80) * 1000, p_model=0.8, ask_size_at_signal=200.0,
        bid_size_at_signal=200.0, deadline_ms=(SLOT + 80) * 1000 + 2000)
    engine_s.books[UP] = Book()
    engine_s.books[UP].apply_book([{"price": 0.54, "size": 200.0}], [{"price": 0.55, "size": 200.0}])
    engine_s.books[UP].last_evt_ms = 1
    engine_s._check_pending(SLOT + 80, tick_ms=(SLOT + 80) * 1000 + 500)
    assert s3 in engine_s.pending, "陈旧盘口不得撮合，应保持 pending"
    engine_s._check_pending(SLOT + 82, tick_ms=(SLOT + 80) * 1000 + 2001)
    assert s3 not in engine_s.pending
    ex3 = dict_rows(db_stale, "executions")[0]
    assert ex3["fill_ok"] == 0 and ex3["note"] == "missed_2s_stale", ex3
    store_s.close()

    # 3) 无 ask：不能无限挂着，到 deadline 标 missed_2s_no_ask。
    db_noask = root / "p0_noask.db"
    engine_n, store_n = make_engine(db_noask, p=0.8)
    s4 = store_n.add_signal({
        "ts": SLOT + 90, "ts_ms": (SLOT + 90) * 1000, "slug": "p0-noask", "token_id": UP,
        "outcome": "Up", "sfo": 90, "stc": 210, "p": 0.8, "px": 0.5, "bid": 0.54,
        "ask": 0.55, "spread": 0.01, "ask_size": 200.0, "bid_size": 200.0,
        "feats": {"px": 0.5}, "strategy": "model", "model_version": engine_n.model_version,
        "config_hash": engine_n.config_hash})
    engine_n.books[UP] = Book()
    engine_n.books[UP].apply_book([{"price": 0.54, "size": 200.0}], [])
    engine_n.books[UP].last_evt_ms = daemon.wall_ms()
    engine_n.pending[s4] = daemon.Pending(
        s4, UP, 0.55, time.time() + 2.0, 1.0, submit_mono_ns=daemon.mono_ns(),
        signal_ts_ms=(SLOT + 90) * 1000, p_model=0.8, ask_size_at_signal=200.0,
        bid_size_at_signal=200.0, deadline_ms=(SLOT + 90) * 1000 + 2000)
    engine_n._check_pending(SLOT + 90, tick_ms=(SLOT + 90) * 1000 + 500)
    assert s4 in engine_n.pending
    engine_n._check_pending(SLOT + 92, tick_ms=(SLOT + 90) * 1000 + 2001)
    assert s4 not in engine_n.pending
    ex4 = dict_rows(db_noask, "executions")[0]
    assert ex4["fill_ok"] == 0 and ex4["note"] == "missed_2s_no_ask", ex4
    store_n.close()

    # 4) 主模型 tick：下单时深度 200 被保留，撮合时深度 60 另存 at_fill。
    db_depth = root / "p0_depth.db"
    engine_d, store_d = make_engine(db_depth, p=0.8)
    for i, s in enumerate((SLOT, SLOT + 30, SLOT + 50, SLOT + 55, SLOT + 60)):
        engine_d.tape.add(UP, s, "BUY", 0.50, 100.0, key=f"dep-{i}")
    engine_d.books[UP] = Book()
    set_book(engine_d, 0.54, 0.55, size=200.0)
    engine_d.tick(SLOT + 60, tick_ms=(SLOT + 60) * 1000)
    assert engine_d.n_sig == 1 and len(engine_d.pending) == 1
    set_book(engine_d, 0.54, 0.55, size=60.0)
    engine_d.tick(SLOT + 61, tick_ms=(SLOT + 61) * 1000)
    assert engine_d.n_fill == 1
    exd = dict_rows(db_depth, "executions")[0]
    assert exd["ask_size_at_signal"] == 200.0 and exd["ask_size_at_fill"] == 60.0, exd
    assert exd["bid_size_at_signal"] == 200.0 and exd["bid_size_at_fill"] == 60.0, exd
    store_d.close()

    # 5) 默认暂停主模型：MODEL_ENTRY_ENABLED=False 时不产生新信号。
    db_pause = root / "p0_pause.db"
    engine_p, store_p = make_engine(db_pause, p=0.8)
    for i, s in enumerate((SLOT, SLOT + 30, SLOT + 50, SLOT + 55, SLOT + 60)):
        engine_p.tape.add(UP, s, "BUY", 0.50, 100.0, key=f"pau-{i}")
    engine_p.books[UP] = Book()
    set_book(engine_p, 0.54, 0.55, size=200.0)
    common.MODEL_ENTRY_ENABLED = False
    engine_p.tick(SLOT + 60, tick_ms=(SLOT + 60) * 1000)
    assert engine_p.n_sig == 0 and not engine_p.pending, "模型入场暂停时不应开新仓"
    store_p.close()
    common.MODEL_ENTRY_ENABLED = True

    # 6) 事务：写入抛错整体回滚。
    db_tx = root / "p0_tx.db"
    store_t = Store(db_tx)
    before = len(dict_rows(db_tx, "events"))
    try:
        with store_t.transaction():
            store_t.event("tx_test", "should_rollback")
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert len(dict_rows(db_tx, "events")) == before, "事务异常后应回滚"
    store_t.close()
    store.close()
    print("  PASS 同 token 第二个 pending 取消且不覆盖；陈旧→missed_2s_stale；"
          "无 ask→missed_2s_no_ask；at_signal/at_fill 深度分离；默认暂停；事务回滚；孤儿单可列出")


# ---------------------------------------------------------------- F. WS handler
def test_ws() -> None:
    print("[F] WS 模块级处理器不依赖 Engine._book")
    class MinimalEngine:
        def __init__(self) -> None:
            self.books: dict[str, Book] = {}

    stub = MinimalEngine()
    assert not hasattr(stub, "_book"), "桩对象刻意不实现私有 _book"
    daemon._handle({"event_type": "book", "asset_id": "tokA", "timestamp": 123456,
                    "bids": [{"price": "0.54", "size": "100"}],
                    "asks": [{"price": "0.55", "size": "120"}]}, stub)
    bk = stub.books["tokA"]
    assert bk.best() == (0.54, 100.0, 0.55, 120.0), bk.best()
    assert bk.last_evt_ms == 123456
    # price_changes 省略 asset_id：应回退到顶层 asset_id；size=0 删除档位。
    daemon._handle({"event_type": "price_change", "asset_id": "tokA", "timestamp": 123457,
                    "price_changes": [{"price": "0.56", "size": "20", "side": "BUY"},
                                      {"price": "0.54", "size": "0", "side": "BUY"},
                                      {"price": "0.55", "size": "0", "side": "SELL"}]}, stub)
    assert bk.best() == (0.56, 20.0, None, None), bk.best()
    # price_changes 自带 asset_id：应更新对应 token 而非顶层 token。
    daemon._handle({"event_type": "price_change", "asset_id": "tokA", "timestamp": 123458,
                    "price_changes": [{"asset_id": "tokB", "price": "0.40", "size": "30",
                                       "side": "SELL"}]}, stub)
    assert stub.books["tokB"].best() == (None, None, 0.40, 30.0)
    print("  PASS 最小桩（无 _book）处理 book / price_change（两种 asset_id 形态）")


def main() -> None:
    common.P_THR_OVERRIDE = 0.70
    stamp = f"shadow_p0_selftest_{os.getpid()}_{time.time_ns()}"
    root = Path(tempfile.gettempdir()) / stamp
    root.mkdir(parents=True)
    print(f"临时目录：{root}")
    try:
        test_fresh(root)
        # 自带的最小 v1 夹具：没有本机旧库也能验证迁移。
        fixture = root / "legacy_v1_fixture"
        fixture.mkdir()
        legacy_fixture = make_legacy_fixture(fixture / "legacy_v1.db")
        print("[B] 旧库迁移（仅复制到临时目录，不触碰源库）")
        cases = [
            ("legacy_v1_synthetic", legacy_fixture, False, False),
            ("shadow_empty_old", HERE / "shadow.db", False, False),
            ("replay_lag_11rows", ROOT / "data_source_probe" / "shadow" / "replay_lag.db", False, True),
            ("shadow_missing_strategy", ROOT / "data_source_probe" / "shadow" / "shadow.db", True, False),
        ]
        ran = 0
        replay_info = None
        for label, legacy, inject, report_check in cases:
            if not legacy.exists():
                print(f"  SKIP {label}：本机未提供旧库 {legacy}")
                continue
            info = test_legacy(root, label, legacy, inject_signal=inject, report_check=report_check)
            ran += 1
            if label == "replay_lag_11rows":
                replay_info = info
        assert ran >= 1, "未找到任何可用于迁移测试的旧库快照"
        if replay_info is not None:
            assert len(dict_rows(replay_info["db"], "outcomes")) == 11
            assert len(dict_rows(replay_info["backup"], "outcomes")) == 11
        print("[C] WAL 活跃写入备份")
        wal_src = (ROOT / "data_source_probe" / "shadow" / "replay_lag.db")
        if not wal_src.exists():
            wal_src = HERE / "shadow.db"
        if not wal_src.exists():
            wal_src = legacy_fixture
        test_wal(root, wal_src, {})
        test_engine(root)
        test_p0_guards(root)
        test_ws()
        print("\n全部通过：P0 遥测、旧库迁移/WAL 备份/幂等、主模型与 WS 均通过离线验收。")
    finally:
        cleanup(root)
        if not root.exists():
            print("临时目录已清理（含只读备份恢复可写后删除）。")


if __name__ == "__main__":
    main()
