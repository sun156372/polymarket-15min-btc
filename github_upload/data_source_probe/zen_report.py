"""在已保存的组外概率上比较三种执行：固定 1.5:1（10% 仓位）／固定 1.5:1（全仓）／凯莉 + 动态出场。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data_probe" / ".pylibs"))
try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
except Exception:  # noqa: BLE001
    pass

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DS = ROOT / "data_source_probe"
FEE_RATE = 0.07
d = pd.read_parquet(DS / "zen" / "panel_model.parquet")
print(f"样本 {len(d):,} 行 / {d.market.nunique()} 市场 | 平均 P={d['P'].mean():.3f}")


def run(policy, frac=0.10, pmin=0.30, cap=0.25, exit_p=0.40, R=0.05, m=1.5):
    bank, peak, mdd, curve = 1.0, 1.0, 0.0, []
    trades = []
    for mid, g in d.groupby("market", sort=False):
        g = g.sort_values("sec").reset_index(drop=True)
        ask = g["ask"].to_numpy(); bid = g["bid"].to_numpy()
        P = g["P"].to_numpy(); stc = g["stc"].to_numpy()
        i = 0
        while i < len(g):
            if P[i] < pmin or ask[i] >= 0.98 or (P[i] - ask[i]) <= 0.02:
                i += 1
                continue
            q = ask[i]
            if policy == "kelly":
                f = max(0.0, min(cap, (P[i] - q) / (1 - q)))
                reason, j, exitp = "end", i + 1, None
                while j < len(g):
                    if stc[j] <= 30 or P[j] < exit_p:
                        exitp = bid[j]
                        reason = "time" if stc[j] <= 30 else "signal"
                        break
                    j += 1
                if exitp is None:
                    exitp, j = bid[min(j, len(g) - 1)], min(j, len(g) - 1)
            else:
                f = frac
                tp, sl = q + m * R, q - R
                reason, j, exitp = "end", i + 1, None
                while j < len(g):
                    if stc[j] <= 30:
                        exitp, reason = bid[j], "time"
                        break
                    if bid[j] >= tp:
                        exitp, reason = tp, "tp"
                        break
                    if bid[j] <= sl:
                        exitp, reason = sl, "sl"
                        break
                    j += 1
                if exitp is None:
                    exitp, j = bid[min(j, len(g) - 1)], min(j, len(g) - 1)
            pnl_unit = (exitp - q) - FEE_RATE * q * (1 - q)
            ret = f * pnl_unit / q
            bank *= (1 + ret)
            peak = max(peak, bank)
            mdd = min(mdd, bank / peak - 1)
            curve.append(bank)
            trades.append({"market": mid, "entry": q, "exit": exitp, "f": f,
                           "pnl_unit": pnl_unit, "ret": ret, "reason": reason})
            i = j + 1 if j > i else i + 1
    return pd.DataFrame(trades), bank, mdd, np.array(curve)


rows = []
for name, kw in (("固定 1.5:1（10% 仓位）", dict(policy="fixed", frac=0.10)),
                 ("固定 1.5:1（全仓）", dict(policy="fixed", frac=1.00)),
                 ("凯莉 + 动态出场", dict(policy="kelly"))):
    t, bank, mdd, curve = run(**kw)
    if t.empty:
        print(f"{name}: 无成交")
        continue
    rows.append({
        "策略": name, "笔数": len(t),
        "胜率": f"{(t['pnl_unit'] > 0).mean():.1%}",
        "每笔每份净 EV": f"{t['pnl_unit'].mean():+.4f}",
        "平均仓位": f"{t['f'].mean():.3f}",
        "期末本金": f"{bank:.3f}x",
        "最大回撤": f"{mdd:.1%}",
        "出场": str(t["reason"].value_counts().to_dict()),
    })
    pd.Series(curve).to_csv(DS / "zen" / f"curve_{kw['policy']}_{kw.get('frac', 'kelly')}.csv", index=False)
print()
print(pd.DataFrame(rows).to_string(index=False))
