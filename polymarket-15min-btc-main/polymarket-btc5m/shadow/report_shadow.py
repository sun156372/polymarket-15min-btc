"""跑完一段时间后，以只读方式读 shadow.db 出影子测试报告（兼容未迁移旧库）。"""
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


def _fmt(v, nd: int = 4) -> str:
    return "—" if v is None else f"{v:+.{nd}f}"


def main() -> None:
    if not DB.exists():
        raise SystemExit(f"数据库不存在：{DB}")
    # 报告绝不写库/触发迁移；旧库缺列时自动回退到兼容字段。
    db = sqlite3.connect(DB.resolve().as_uri() + "?mode=ro", uri=True)
    q = lambda s, *a: db.execute(s, a).fetchall()  # noqa: E731

    def cols(table: str) -> set[str]:
        return {r[1] for r in q(f'PRAGMA table_info("{table}")')}

    sig_cols, ex_cols, out_cols = cols("signals"), cols("executions"), cols("outcomes")
    has_tbl = lambda t: bool(q("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", t))  # noqa: E731
    has_path = has_tbl("position_path")
    ver = q("PRAGMA user_version")[0][0]

    ts_ms_expr = "ts_ms" if "ts_ms" in sig_cols else "ts*1000"
    n_sig, n_mk = q("SELECT COUNT(*), COUNT(DISTINCT slug) FROM signals")[0]
    span = q(f"SELECT MIN({ts_ms_expr}), MAX({ts_ms_expr}) FROM signals")[0]
    hours = ((span[1] or 0) - (span[0] or 0)) / 3_600_000 if n_sig else 0
    print(f"schema v{ver} / 信号 {n_sig} 条 / 覆盖 {n_mk} 个市场 / {hours:.1f} 小时 "
          f"→ 每小时 {n_sig / hours if hours else 0:.1f} 条")

    print("\n--- A/B 对照（strategy 列）---")
    strat = "s.strategy" if "strategy" in sig_cols else "'model'"
    rows = q(f"SELECT {strat} AS strategy, COUNT(DISTINCT s.id), COUNT(o.signal_id),"
             "       ROUND(AVG(o.net),4), ROUND(SUM(o.net),2),"
             "       ROUND(AVG(o.exit_bid - o.entry),4),"
             "       SUM(CASE WHEN o.net > 0 THEN 1 ELSE 0 END)"
             "  FROM signals s LEFT JOIN outcomes o ON o.signal_id = s.id GROUP BY 1")
    for st, ns, nc, an, sn, apx, nw in rows:
        wr = f"{nw / nc:.1%}" if nc else "—"
        print(f"  {st or 'model':14s} 信号 {ns:4d} / 结算 {nc:4d} / 平均净 {an} / 合计净 {sn} / "
              f"平均价格变动 {apx} / 胜率 {wr}")

    print("\n--- 模型版本 / 配置哈希 ---")
    if "model_version" in sig_cols and "config_hash" in sig_cols:
        for st, mv, ch, n, net in q(
                "SELECT COALESCE(s.strategy,'model'), COALESCE(s.model_version,'(旧数据未记录)'),"
                "       COALESCE(s.config_hash,'(旧数据未记录)'), COUNT(DISTINCT s.id),"
                "       ROUND(AVG(o.net),4) FROM signals s LEFT JOIN outcomes o ON o.signal_id=s.id"
                " GROUP BY 1,2,3 ORDER BY 1,2,3"):
            print(f"  {st:14s} model={mv} config={ch[:16] if ch else ch} 信号 {n} 平均净 {net}")
    else:
        print("  旧 schema 缺少 model_version/config_hash，请由 daemon 启动迁移后采集新数据。")

    print("\n--- 模拟执行 ---")
    lat = "ROUND(AVG(latency_ms),3)" if "latency_ms" in ex_cols else "NULL"
    flat = "ROUND(AVG(fill_latency_ms),3)" if "fill_latency_ms" in ex_cols else "NULL"
    src = "COALESCE(latency_source,'(旧数据未标注)')" if "latency_source" in ex_cols else "'(旧schema)'"
    for row in q(f"SELECT fill_ok, COUNT(*), {lat}, {flat}, ROUND(AVG(slippage),4),"
                 " ROUND(AVG(ask_size_at_signal),0), " + src +
                 " FROM executions GROUP BY fill_ok, " + src):
        lat_txt = "—" if row[2] is None else f"{row[2]}ms"
        fill_txt = "—" if row[3] is None else f"{row[3]}ms"
        print(f"  fill_ok={row[0]}: {row[1]} 笔  信号延迟 {lat_txt}  发单→成交/超时 {fill_txt}  "
              f"平均滑点 {row[4]}  平均可吃量 {row[5]}  [{row[6]}]")

    print("\n--- 结算 ---")
    fe = "ROUND(AVG(fee_entry),6)" if "fee_entry" in out_cols else "NULL"
    fx = "ROUND(AVG(fee_exit),6)" if "fee_exit" in out_cols else "NULL"
    win_expr = "COALESCE(won, CASE WHEN net > 0 THEN 1 ELSE 0 END)" if "won" in out_cols else "CASE WHEN net > 0 THEN 1 ELSE 0 END"
    r = q("SELECT COUNT(*), ROUND(AVG(gross),4), ROUND(AVG(fee),4), ROUND(AVG(net),4), "
          "ROUND(SUM(net),2), ROUND(AVG(mfe),4), ROUND(AVG(mae),4), ROUND(AVG(hold_s),0), "
          f"{fe}, {fx}, SUM(CASE WHEN {win_expr} = 1 THEN 1 ELSE 0 END) FROM outcomes")[0]
    print(f"  笔数 {r[0]}  毛收益 {_fmt(r[1])}  手续费 {r[2]}（入场腿 {r[8]} / 出场腿 {r[9]}）  "
          f"净收益 {_fmt(r[3])}  合计净 {r[4]}  MFE {r[5]}  MAE {r[6]}  平均持有 {r[7]}s")
    if r[0]:
        print(f"  胜率 {r[10] / r[0]:.1%}（won 字段：net > 0）")

    print("\n--- 出场原因 ---")
    reason_col = "exit_reason" if "exit_reason" in out_cols else "exit_kind"
    for reason, n, an in q(f"SELECT COALESCE({reason_col},'(未记录)'), COUNT(*), ROUND(AVG(net),4)"
                           " FROM outcomes GROUP BY 1 ORDER BY 2 DESC"):
        print(f"  {reason}: {n} 笔  平均净 {an}")

    print("\n--- 持仓路径 position_path ---")
    if has_path:
        p = q("SELECT COUNT(*), COUNT(DISTINCT signal_id), COALESCE(AVG(c),0), COALESCE(MIN(c),0),"
              " COALESCE(MAX(c),0) FROM (SELECT signal_id, COUNT(*) c FROM position_path"
              " GROUP BY signal_id)")[0]
        pn = q("SELECT COUNT(*), COUNT(DISTINCT signal_id) FROM position_path")[0]
        print(f"  记录 {pn[0]} 个时点 / {pn[1]} 个持仓 / 每仓平均 {p[2]:.1f} 点（最少 {p[3]}，最多 {p[4]}）")
    else:
        print("  旧库尚无 position_path 表（只读报告不会迁移）。")

    print("\n--- 按方向 ---")
    for outc, n, net in q("SELECT s.outcome, COUNT(*), ROUND(AVG(o.net),4) FROM signals s "
                          "JOIN outcomes o ON o.signal_id=s.id GROUP BY s.outcome"):
        print(f"  {outc}: {n} 笔  平均净 {net}")

    print("\n--- 特征快照（最近 3 条）---")
    p_expr = "ROUND(p,3)" if "p" in sig_cols else "NULL"
    for ts, tsms, st, p, ask, px, sp in q(
            f"SELECT ts, {ts_ms_expr}, {strat}, {p_expr}, ask, ROUND(px,3), ROUND(spread,3) "
            "FROM signals s ORDER BY s.id DESC LIMIT 3"):
        print(f"  ts={ts} ts_ms={tsms} strategy={st} P={p} px={px} ask={ask} spread={sp}")
    db.close()


if __name__ == "__main__":
    main()
