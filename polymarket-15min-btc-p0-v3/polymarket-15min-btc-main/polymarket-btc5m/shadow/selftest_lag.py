"""策略 B 的离线自测：不联网，用构造的盘口和参考价跑一遍
信号 → 成交 → 60 秒后结算 → 落库，并检查 4 个负例都被正确拒绝。

    python selftest_lag.py
"""
from __future__ import annotations

import os

os.environ["SHADOW_NO_FILE_LOG"] = "1"

import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

from common import config_fingerprint  # noqa: E402
from live import Book, Market  # noqa: E402
from refs import RefSeries  # noqa: E402
from store import Store  # noqa: E402
from strategy_lag import LagStrategy  # noqa: E402

SLOT, END = 1_000_000, 1_000_300
UP, DOWN = "tok_up", "tok_down"


def tmpdir() -> Path:
    """找一个真正可写的目录。某些受限环境里 mkdtemp 出来的目录不可写（SQLite 打不开），
    所以这里不用 mkdtemp，而是自己 mkdir 一个带 pid/时间的目录并实测写一次。"""
    import time

    tag = f"pm_selftest_{os.getpid()}_{int(time.time())}"
    for parent in (Path(tempfile.gettempdir()), Path(__file__).resolve().parent):
        d = parent / tag
        try:
            d.mkdir(parents=True, exist_ok=True)
            (d / ".w").write_text("ok", encoding="utf-8")
            (d / ".w").unlink()
            import sqlite3

            c = sqlite3.connect(str(d / "probe.db"))
            c.execute("create table if not exists t(a)")
            c.close()
            (d / "probe.db").unlink()
            return d
        except (OSError, sqlite3.Error):
            continue
    raise SystemExit("找不到可写目录，无法运行自测（可用 TMP/TEMP 指定一个可写目录）")


def make_market() -> Market:
    return Market(slug=f"btc-updown-5m-{SLOT}", condition_id="c1", slot_epoch=SLOT,
                  end_epoch=END, tokens=[UP, DOWN], outcomes=["Up", "Down"])


def make_book(bid: float, ask: float, size: float = 120.0) -> dict[str, Book]:
    b = Book()
    b.apply_book([{"price": bid, "size": size}], [{"price": ask, "size": size}])
    b.last_evt_ms = int(time.time() * 1000)      # P0：模拟“刚刚收到行情”的新鲜盘口
    return {UP: b, DOWN: Book()}


def rising_refs(rate: float = 0.00002) -> RefSeries:
    """每秒 +rate（rate=2e-5 → 60 秒约 +0.12%）。"""
    r = RefSeries()
    for s in range(SLOT, SLOT + 400):
        r.add(s, 100_000 * (1 + rate) ** (s - SLOT))
    return r


def flat_refs() -> RefSeries:
    r = RefSeries()
    for s in range(SLOT, SLOT + 400):
        r.add(s, 100_000.0)
    return r


def run_case(name: str, *, mids: tuple, refs: RefSeries, expect_signal: bool) -> None:
    tmp = tmpdir() / "t.db"
    store = Store(tmp)
    lag = LagStrategy(store, qty=50.0)
    mk = make_market()
    books = make_book(mids[0], mids[1])
    for t in range(SLOT + 45, SLOT + 61):          # 先铺 10 秒以上的中间价历史
        lag.tick(t, mk, books, refs, tick_ms=t * 1000)
    n_sig = lag.n_sig
    ok = (n_sig == 1) if expect_signal else (n_sig == 0)
    print(f"  {'PASS' if ok else 'FAIL'} {name:28s} 信号={n_sig}（期望 {1 if expect_signal else 0}）"
          f" 跳过原因={dict(lag.last_skip)}")
    if not ok:
        raise SystemExit(1)
    store.close()


def main() -> None:
    print("[1] 正例：中间价 0.65、参考价 60 秒涨 0.12% → 应触发")
    tmp = tmpdir() / "pos.db"
    store = Store(tmp)
    lag = LagStrategy(store, qty=50.0)
    mk = make_market()
    refs = rising_refs()
    books = make_book(0.64, 0.66)

    for t in range(SLOT + 45, SLOT + 61):
        lag.tick(t, mk, books, refs, tick_ms=t * 1000)
    assert lag.n_sig == 1, f"应触发 1 次，实际 {lag.n_sig}"
    assert lag.n_fill == 1, f"taker 单应当场成交，实际成交 {lag.n_fill}"
    assert len(lag.pos) == 1 and any(p.token == UP for p in lag.pos.values())

    # 价格涨到 0.70，60 秒后结算
    books = make_book(0.70, 0.72)
    for t in range(SLOT + 62, SLOT + 123):
        lag.tick(t, mk, books, refs, tick_ms=t * 1000)
    assert lag.n_closed == 1, f"应结算 1 次，实际 {lag.n_closed}"
    exec_row = store.db.execute(
        "SELECT fill_ok, fill_price, slippage, latency_ms, fill_latency_ms, latency_source,"
        " signal_ts_ms, submit_ts_ms, fill_ts_ms FROM executions").fetchone()
    cols = ("entry, exit_bid, gross, fee, net, hold_s, mfe, mae, fee_entry, fee_exit, won,"
            " settlement_px, exit_reason, entry_ts_ms, exit_ts_ms, model_version, config_hash")
    rec = [d[0] for d in store.db.execute(f"SELECT {cols} FROM outcomes").description]
    out_row = store.db.execute(f"SELECT {cols} FROM outcomes").fetchone()
    out = dict(zip(rec, out_row))
    sig_row = store.db.execute(
        "SELECT strategy, sfo, ask, ts, ts_ms, model_version, config_hash FROM signals").fetchone()
    print(f"  信号行 strategy={sig_row[0]} sfo={sig_row[1]} ask={sig_row[2]}")
    print(f"  成交 fill_ok={exec_row[0]} 价={exec_row[1]:.3f} 滑点={exec_row[2]:+.3f}")
    print(f"  结算 买入={out['entry']:.3f} 卖出={out['exit_bid']:.3f} 毛={out['gross']:+.4f} "
          f"费={out['fee']:.4f} 净={out['net']:+.4f} 持有={out['hold_s']:.0f}s "
          f"MFE={out['mfe']:+.4f} MAE={out['mae']:+.4f} won={out['won']}")
    assert exec_row[0] == 1 and abs(out["hold_s"] - 60) <= 1, "成交/持有逻辑不对"
    assert out["net"] > 0, "0.66 买入 0.70 卖出应该是正收益"

    # P0 遥测：毫秒时间戳与单调时钟延迟（不再用墙钟减整秒边界）。
    sig_ts_ms = (SLOT + 60) * 1000
    exit_ts_ms = (SLOT + 120) * 1000
    assert sig_row[3:] == (SLOT + 60, sig_ts_ms, "momentum_lag_rule_v1",
                           config_fingerprint("momentum_lag", qty=50.0)), sig_row
    assert exec_row[3] >= 0 and exec_row[4] >= 0 and exec_row[5] == "monotonic", exec_row
    assert exec_row[6:] == (sig_ts_ms, sig_ts_ms, sig_ts_ms), exec_row

    # 逐腿费用、结算字段与方向性 MFE/MAE。
    fee_entry = round(0.07 * 0.66 * (1 - 0.66), 6)
    fee_exit = round(0.07 * 0.70 * (1 - 0.70), 6)
    assert out["fee_entry"] == fee_entry and out["fee_exit"] == fee_exit, out
    assert out["fee_entry"] != out["fee_exit"], "应分别按 0.66/0.70 计两腿"
    assert out["fee"] == round(fee_entry + fee_exit, 6), out
    assert out["gross"] == 0.04 and out["fee"] == 0.030408 and out["net"] == 0.009592, out
    assert out["mfe"] == 0.04 and out["mae"] == 0.0, out
    assert out["won"] == 1 and out["settlement_px"] == 0.70 and out["exit_reason"] == "timeout"
    assert out["entry_ts_ms"] == sig_ts_ms and out["exit_ts_ms"] == exit_ts_ms, out
    assert out["model_version"] == "momentum_lag_rule_v1"
    assert out["config_hash"] == config_fingerprint("momentum_lag", qty=50.0)

    paths = store.db.execute(
        "SELECT ts_ms, bid, ask, p_model, px, sfo FROM position_path ORDER BY ts_ms").fetchall()
    want_ts = [sig_ts_ms] + list(range((SLOT + 62) * 1000, exit_ts_ms + 1, 1000))
    assert [p[0] for p in paths] == want_ts, f"路径时点不对：{len(paths)}"
    assert all(p[3] is None for p in paths), "规则策略没有模型概率，p_model 必须为 NULL"
    assert paths[0][1:] == (0.64, 0.66, None, 0.65, 60.0), paths[0]
    assert paths[-1][1:] == (0.70, 0.72, None, 0.71, 120.0), paths[-1]
    assert store.by_strategy()["momentum_lag"]["closed"] == 1
    store.close()
    print("  PASS\n")

    print("[2] 负例")
    run_case("参考价没涨（r60=0）", mids=(0.64, 0.66), refs=flat_refs(), expect_signal=False)
    run_case("中间价 0.75 超区间", mids=(0.74, 0.76), refs=rising_refs(), expect_signal=False)
    run_case("中间价 0.55 低于区间", mids=(0.54, 0.56), refs=rising_refs(), expect_signal=False)

    # 「10 秒内跌太多」：先高后跌
    tmp = tmpdir() / "drop.db"
    store = Store(tmp)
    lag = LagStrategy(store, qty=50.0)
    mk, refs = make_market(), rising_refs()
    for t in range(SLOT + 45, SLOT + 56):
        lag.tick(t, mk, make_book(0.68, 0.70), refs, tick_ms=t * 1000)     # mid 0.69
    for t in range(SLOT + 56, SLOT + 61):
        lag.tick(t, mk, make_book(0.63, 0.65), refs, tick_ms=t * 1000)     # mid 0.64，10 秒内跌 5 分
    ok = lag.n_sig == 0
    print(f"  {'PASS' if ok else 'FAIL'} {'10 秒内跌 5 分':28s} 信号={lag.n_sig} 跳过={dict(lag.last_skip)}")
    store.close()
    if not ok:
        raise SystemExit(1)

    print("\n全部通过：策略 B 的信号/成交/结算/过滤逻辑可离线复现。")


if __name__ == "__main__":
    main()
