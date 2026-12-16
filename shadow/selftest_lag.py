"""策略 B 的离线自测：不联网，用构造的盘口和参考价跑一遍
信号 → 成交 → 60 秒后结算 → 落库，并检查 4 个负例都被正确拒绝。

    python selftest_lag.py
"""
from __future__ import annotations

import os

os.environ["SHADOW_NO_FILE_LOG"] = "1"

import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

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
        lag.tick(t, mk, books, refs)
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
        lag.tick(t, mk, books, refs)
    assert lag.n_sig == 1, f"应触发 1 次，实际 {lag.n_sig}"
    assert lag.n_fill == 1, f"taker 单应当场成交，实际成交 {lag.n_fill}"
    assert UP in lag.pos

    # 价格涨到 0.70，60 秒后结算
    books = make_book(0.70, 0.72)
    for t in range(SLOT + 62, SLOT + 123):
        lag.tick(t, mk, books, refs)
    assert lag.n_closed == 1, f"应结算 1 次，实际 {lag.n_closed}"
    exec_row = store.db.execute("SELECT fill_ok, fill_price, slippage FROM executions").fetchone()
    out_row = store.db.execute("SELECT entry, exit_bid, gross, fee, net, hold_s FROM outcomes").fetchone()
    sig_row = store.db.execute("SELECT strategy, sfo, ask FROM signals").fetchone()
    print(f"  信号行 strategy={sig_row[0]} sfo={sig_row[1]} ask={sig_row[2]}")
    print(f"  成交 fill_ok={exec_row[0]} 价={exec_row[1]:.3f} 滑点={exec_row[2]:+.3f}")
    print(f"  结算 买入={out_row[0]:.3f} 卖出={out_row[1]:.3f} 毛={out_row[2]:+.4f} "
          f"费={out_row[3]:.4f} 净={out_row[4]:+.4f} 持有={out_row[5]:.0f}s")
    assert exec_row[0] == 1 and abs(out_row[5] - 60) <= 1, "成交/持有逻辑不对"
    assert out_row[4] > 0, "0.66 买入 0.70 卖出应该是正收益"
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
        lag.tick(t, mk, make_book(0.68, 0.70), refs)     # mid 0.69
    for t in range(SLOT + 56, SLOT + 61):
        lag.tick(t, mk, make_book(0.63, 0.65), refs)     # mid 0.64，10 秒内跌 5 分
    ok = lag.n_sig == 0
    print(f"  {'PASS' if ok else 'FAIL'} {'10 秒内跌 5 分':28s} 信号={lag.n_sig} 跳过={dict(lag.last_skip)}")
    store.close()
    if not ok:
        raise SystemExit(1)

    print("\n全部通过：策略 B 的信号/成交/结算/过滤逻辑可离线复现。")


if __name__ == "__main__":
    main()
