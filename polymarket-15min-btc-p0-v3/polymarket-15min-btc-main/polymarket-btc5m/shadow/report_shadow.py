"""跑完一段时间后，以只读方式读 shadow.db 出影子测试报告（兼容未迁移旧库）。

P0 口径：
  * 空值不参与均值（SQL AVG 本身忽略 NULL），并单独显示 NULL 计数；
  * 胜率只用 won 非空的结算行，不用 COALESCE 把 NULL won 当成 net>0；
  * 已成交但无结算的行（孤儿单）单独列出，不混入统计。
"""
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


def _rate(wins, n) -> str:
    return f"{wins / n:.1%}" if n else "—"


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

    print("\n--- 数据质量 / NULL 计数 ---")
    sig_nulls = [c for c in ("model_version", "config_hash", "p", "ask", "bid") if c in sig_cols]
    if sig_nulls:
        exprs = ", ".join(f"SUM(CASE WHEN {c} IS NULL THEN 1 ELSE 0 END)" for c in sig_nulls)
        row = q(f"SELECT {exprs} FROM signals")[0]
        print("  signals NULL：" + " / ".join(f"{c}={v}" for c, v in zip(sig_nulls, row)))
    ex_nulls = [c for c in ("latency_source", "fill_latency_ms", "ask_size_at_signal",
                            "ask_size_at_fill", "bid_size_at_signal", "bid_size_at_fill")
                if c in ex_cols]
    if ex_nulls:
        exprs = ", ".join(f"SUM(CASE WHEN {c} IS NULL THEN 1 ELSE 0 END)" for c in ex_nulls)
        row = q(f"SELECT {exprs} FROM executions")[0]
        print("  executions NULL：" + " / ".join(f"{c}={v}" for c, v in zip(ex_nulls, row)))
    out_nulls = [c for c in ("net", "gross", "fee", "won", "fee_entry", "fee_exit",
                             "mfe", "mae") if c in out_cols]
    if out_nulls:
        exprs = ", ".join(f"SUM(CASE WHEN {c} IS NULL THEN 1 ELSE 0 END)" for c in out_nulls)
        row = q(f"SELECT {exprs} FROM outcomes")[0]
        print("  outcomes NULL：" + " / ".join(f"{c}={v}" for c, v in zip(out_nulls, row)))

    print("\n--- 孤儿成交（fill_ok=1 但无 outcomes）---")
    if has_tbl("outcomes") and has_tbl("executions"):
        o_strat = "s.strategy" if "strategy" in sig_cols else "'model'"
        o_ts = "e.fill_ts_ms" if "fill_ts_ms" in ex_cols else "e.fill_ts*1000"
        orphans = q(f"SELECT e.signal_id, {o_strat}, e.fill_price, {o_ts}"
                    "  FROM executions e LEFT JOIN outcomes o ON o.signal_id = e.signal_id"
                    "  LEFT JOIN signals s ON s.id = e.signal_id"
                    " WHERE e.fill_ok = 1 AND o.signal_id IS NULL ORDER BY e.signal_id")
        if orphans:
            print(f"  {len(orphans)} 笔（不伪造结算；需人工/后续对账）：" +
                  " ".join(f"#{r[0]}({r[1]})" for r in orphans))
        else:
            print("  无")
    else:
        print("  旧库缺少 executions/outcomes，跳过。")

    print("\n--- A/B 对照（strategy 列）---")
    strat = "s.strategy" if "strategy" in sig_cols else "'model'"
    won_sel = ("COUNT(o.won), SUM(CASE WHEN o.won = 1 THEN 1 ELSE 0 END)"
               if "won" in out_cols else ("CASE WHEN o.net > 0 THEN 1 ELSE 0 END",))
    if "won" in out_cols:
        rows = q(f"SELECT {strat} AS strategy, COUNT(DISTINCT s.id), COUNT(o.signal_id),"
                 "       COUNT(o.net), ROUND(AVG(o.net),4), ROUND(SUM(o.net),2),"
                 "       ROUND(AVG(o.exit_bid - o.entry),4), COUNT(o.won),"
                 "       SUM(CASE WHEN o.won = 1 THEN 1 ELSE 0 END)"
                 "  FROM signals s LEFT JOIN outcomes o ON o.signal_id = s.id GROUP BY 1")
    else:
        rows = q(f"SELECT {strat} AS strategy, COUNT(DISTINCT s.id), COUNT(o.signal_id),"
                 "       COUNT(o.net), ROUND(AVG(o.net),4), ROUND(SUM(o.net),2),"
                 "       ROUND(AVG(o.exit_bid - o.entry),4), 0,"
                 "       SUM(CASE WHEN o.net > 0 THEN 1 ELSE 0 END)"
                 "  FROM signals s LEFT JOIN outcomes o ON o.signal_id = s.id GROUP BY 1")
    for st, ns, nc, nnet, an, sn, apx, nwon, nwin in rows:
        print(f"  {st or 'model':14s} 信号 {ns:4d} / 结算 {nc:4d}（有净额 {nnet}） / 平均净 {an} /"
              f" 合计净 {sn} / 平均价格变动 {apx} / 胜率 {_rate(nwin or 0, nwon or 0)}")

    print("\n--- 模型版本 / 配置哈希（空值单列，不填充）---")
    if "model_version" in sig_cols and "config_hash" in sig_cols:
        for st, mv, ch, n, nnet, net in q(
                "SELECT s.strategy, s.model_version, s.config_hash, COUNT(DISTINCT s.id),"
                "       COUNT(o.net), ROUND(AVG(o.net),4)"
                "  FROM signals s LEFT JOIN outcomes o ON o.signal_id = s.id"
                " GROUP BY 1,2,3 ORDER BY 1,2,3"):
            print(f"  {str(st):14s} model={mv} config={ch[:16] if ch else ch} "
                  f"信号 {n} 有净额 {nnet} 平均净 {net}")
    else:
        print("  旧 schema 缺少 model_version/config_hash，请由 daemon 启动迁移后采集新数据。")

    print("\n--- 模拟执行 ---")
    lat = "ROUND(AVG(latency_ms),3)" if "latency_ms" in ex_cols else "NULL"
    flat = "ROUND(AVG(fill_latency_ms),3)" if "fill_latency_ms" in ex_cols else "NULL"
    src = "e.latency_source" if "latency_source" in ex_cols else "'(旧schema)'"
    strat_ex = "s.strategy" if "strategy" in sig_cols else "'model'"
    ex_rows = q(f"SELECT e.fill_ok, {src}, {strat_ex}, COUNT(*), {lat}, {flat},"
                "       ROUND(AVG(e.slippage),4), ROUND(AVG(e.ask_size_at_signal),0)"
                "  FROM executions e LEFT JOIN signals s ON s.id = e.signal_id"
                f" GROUP BY e.fill_ok, {src}, {strat_ex} ORDER BY 1,2,3")
    for row in ex_rows:
        lat_txt = "—" if row[4] is None else f"{row[4]}ms"
        fill_txt = "—" if row[5] is None else f"{row[5]}ms"
        print(f"  fill_ok={row[0]} src={row[1]} {str(row[2]):14s}: {row[3]} 笔  "
              f"信号延迟 {lat_txt}  发单→成交/超时 {fill_txt}  "
              f"平均滑点 {row[6]}  平均信号时深度 {row[7]}")

    print("\n--- 原始深度（at_signal vs at_fill）---")
    need = ("ask_size_at_signal", "ask_size_at_fill", "bid_size_at_signal", "bid_size_at_fill")
    if all(c in ex_cols for c in need):
        r = q("SELECT COUNT(*), COUNT(ask_size_at_signal), ROUND(AVG(ask_size_at_signal),0),"
              " COUNT(ask_size_at_fill), ROUND(AVG(ask_size_at_fill),0),"
              " COUNT(bid_size_at_signal), ROUND(AVG(bid_size_at_signal),0),"
              " COUNT(bid_size_at_fill), ROUND(AVG(bid_size_at_fill),0),"
              " SUM(CASE WHEN fill_ok=1 AND ask_size_at_signal IS NOT NULL"
              "          AND ask_size_at_fill IS NOT NULL"
              "          AND ask_size_at_fill != ask_size_at_signal THEN 1 ELSE 0 END)"
              " FROM executions")[0]
        print(f"  ask: 信号时 {r[2]}（{r[1]} 条有值）→ 撮合时 {r[4]}（{r[3]} 条有值）；"
              f"bid: 信号时 {r[6]}（{r[5]} 条有值）→ 撮合时 {r[8]}（{r[7]} 条有值）")
        print(f"  成交行中 ask_size 在信号→撮合之间发生变化的有 {r[9] or 0} 笔"
              "（旧数据被覆盖，新数据保留原始值）")
    else:
        print("  当前库缺少 at_fill 深度列（旧 schema），仅新采集数据可用。")

    print("\n--- 结算（均值仅按非空值，NULL 单独显示）---")
    fe = "ROUND(AVG(fee_entry),6)" if "fee_entry" in out_cols else "NULL"
    fx = "ROUND(AVG(fee_exit),6)" if "fee_exit" in out_cols else "NULL"
    won_expr = "COUNT(won), SUM(CASE WHEN won = 1 THEN 1 ELSE 0 END)" if "won" in out_cols else "0, 0"
    r = q("SELECT COUNT(*), COUNT(net), ROUND(AVG(gross),4), ROUND(AVG(fee),4), ROUND(AVG(net),4),"
          " ROUND(SUM(net),2), ROUND(AVG(mfe),4), ROUND(AVG(mae),4), ROUND(AVG(hold_s),0), "
          f"{fe}, {fx}, {won_expr} FROM outcomes")[0]
    print(f"  笔数 {r[0]}（净额非空 {r[1]}）  毛收益 {_fmt(r[2])}  手续费 {r[3]}"
          f"（入场腿 {r[9]} / 出场腿 {r[10]}）  净收益 {_fmt(r[4])}  合计净 {r[5]}  "
          f"MFE {r[6]}  MAE {r[7]}  平均持有 {r[8]}s")
    print(f"  胜率 {_rate(r[12] or 0, r[11] or 0)}（won 非空 {r[11]} 条；NULL {r[0] - (r[11] or 0)} 条不计入）")

    print("\n--- 出场原因（空值单列）---")
    reason_col = "exit_reason" if "exit_reason" in out_cols else ("exit_kind" if "exit_kind" in out_cols else None)
    if reason_col:
        for reason, n, an in q(f"SELECT {reason_col}, COUNT(*), ROUND(AVG(net),4)"
                               " FROM outcomes GROUP BY 1 ORDER BY 2 DESC"):
            print(f"  {reason if reason is not None else '(NULL)'}: {n} 笔  平均净 {an}")
    else:
        print("  旧库无 exit_reason/exit_kind 列。")

    print("\n--- 持仓路径 position_path ---")
    if has_path:
        p = q("SELECT COUNT(*), COUNT(DISTINCT signal_id), COALESCE(AVG(c),0),"
              " COALESCE(MIN(c),0), COALESCE(MAX(c),0) FROM"
              " (SELECT signal_id, COUNT(*) c FROM position_path GROUP BY signal_id)")[0]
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
