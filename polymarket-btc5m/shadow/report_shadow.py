"""跑完一段时间后，读 shadow.db 出影子测试报告。"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
DB = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "shadow.db"

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
except Exception:  # noqa: BLE001
    pass


def main() -> None:
    db = sqlite3.connect(str(DB))
    q = lambda s, *a: db.execute(s, a).fetchall()  # noqa: E731

    n_sig, n_mk = q("SELECT COUNT(*), COUNT(DISTINCT slug) FROM signals")[0]
    span = q("SELECT MIN(ts), MAX(ts) FROM signals")[0]
    hours = ((span[1] or 0) - (span[0] or 0)) / 3600 if n_sig else 0
    print(f"信号 {n_sig} 条 / 覆盖 {n_mk} 个市场 / {hours:.1f} 小时 "
          f"→ 每小时 {n_sig / hours if hours else 0:.1f} 条")

    print("\n--- A/B 对照（strategy 列）---")
    rows = q("SELECT s.strategy, COUNT(DISTINCT s.id), COUNT(o.signal_id),"
             "       ROUND(AVG(o.net),4), ROUND(SUM(o.net),2),"
             "       ROUND(AVG(o.exit_bid - o.entry),4),"
             "       SUM(CASE WHEN o.net > 0 THEN 1 ELSE 0 END)"
             "  FROM signals s LEFT JOIN outcomes o ON o.signal_id = s.id GROUP BY s.strategy")
    for st, ns, nc, an, sn, apx, nw in rows:
        wr = f"{nw / nc:.1%}" if nc else "—"
        print(f"  {st or 'model':14s} 信号 {ns:4d} / 结算 {nc:4d} / 平均净 {an} / 合计净 {sn} / "
              f"平均价格变动 {apx} / 胜率 {wr}")

    print("\n--- 模拟执行 ---")
    for row in q("SELECT fill_ok, COUNT(*), ROUND(AVG(latency_ms),1), ROUND(AVG(slippage),4), "
                 "ROUND(AVG(ask_size_at_signal),0) FROM executions GROUP BY fill_ok"):
        print(f"  fill_ok={row[0]}: {row[1]} 笔  平均延迟 {row[2]}ms  平均滑点 {row[3]}  平均可吃量 {row[4]}")

    print("\n--- 结算 ---")
    r = q("SELECT COUNT(*), ROUND(AVG(gross),4), ROUND(AVG(fee),4), ROUND(AVG(net),4), "
          "ROUND(SUM(net),2), ROUND(AVG(mfe),4), ROUND(AVG(mae),4), ROUND(AVG(hold_s),0) FROM outcomes")[0]
    print(f"  笔数 {r[0]}  毛收益 {r[1]}  手续费 {r[2]}  净收益 {r[3]}  合计净 {r[4]}  "
          f"MFE {r[5]}  MAE {r[6]}  平均持有 {r[7]}s")
    w = q("SELECT COUNT(*) FROM outcomes WHERE net > 0")[0][0]
    if r[0]:
        print(f"  胜率 {w / r[0]:.1%}")

    print("\n--- 按方向 ---")
    for slug, outc, n, net in q("SELECT s.slug, s.outcome, COUNT(*), ROUND(AVG(o.net),4) FROM signals s "
                                "JOIN outcomes o ON o.signal_id=s.id GROUP BY s.outcome"):
        print(f"  {outc}: {n} 笔  平均净 {net}")

    print("\n--- 特征快照（最近 3 条）---")
    for ts, p, ask, px, sp in q("SELECT ts, ROUND(p,3), ask, ROUND(px,3), ROUND(spread,3) "
                                "FROM signals ORDER BY id DESC LIMIT 3"):
        print(f"  ts={ts} P={p} px={px} ask={ask} spread={sp}")


if __name__ == "__main__":
    main()
