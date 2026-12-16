"""领先-滞后三张图。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data_probe" / ".pylibs"))
try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
except Exception:  # noqa: BLE001
    pass

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

for f in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyhbd.ttc"):
    if Path(f).exists():
        fm.fontManager.addfont(f)
plt.rcParams["font.family"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150

OUT = ROOT / "data_source_probe" / "cex"
lc = pd.read_csv(OUT / "lagcorr_up.csv")
ev = pd.read_csv(OUT / "event_up.csv")
ev_tr = pd.read_csv(OUT / "lag_trade_ev.csv")

# ---- 图 1：滞后相关
fig, ax = plt.subplots(figsize=(7.8, 4.3))
peaks = []
for h, c, mk in ((5, "#2f6db5", "o"), (10, "#e07b39", "s")):
    s = lc[lc["h"] == h].sort_values("lag_s")
    ax.plot(s["lag_s"], s["corr"], mk + "-", color=c, lw=1.7, ms=4.5, label=f"{h} 秒变化")
    i = s["corr"].abs().idxmax()
    peaks.append((h, int(s.loc[i, "lag_s"]), float(s.loc[i, "corr"])))
ax.axvline(0, color="#888", lw=1, ls=":")
box = "\n".join(f"{h}s 变化：峰值 lag={lag:+d}s, corr={co:.3f}" for h, lag, co in peaks)
ax.text(0.03, 0.05, box, transform=ax.transAxes, fontsize=8, va="bottom",
        bbox={"facecolor": "white", "edgecolor": "#ccc", "boxstyle": "round,pad=0.4"})
ax.axhline(0, color="#c0392b", lw=1, ls=":")
ax.set_xlabel("滞后 k（秒）　k>0 = Polymarket 落后 Binance　k<0 = Polymarket 领先")
ax.set_ylabel("相关系数")
ax.set_title("领先-滞后曲线：峰值在 k = −1~0，半衰 <3 秒")
ax.legend(fontsize=8.5)
ax.grid(alpha=0.25, ls="--")
fig.tight_layout()
fig.savefig(OUT / "fig_lag_corr.png", bbox_inches="tight")
plt.close(fig)

# ---- 图 2：事件后追赶曲线
fig, ax = plt.subplots(figsize=(7.6, 4.3))
s = ev[np.isclose(ev["q"], 0.98)]
for side, c in (("急涨", "#1a7f37"), ("急跌", "#c0392b")):
    t = s[s["side"] == side].sort_values("k")
    ax.plot(t["k"], t["mean"] * 100, "o-", color=c, lw=1.8, ms=5, label=f"Binance 5s {side} ≥0.07%")
ax.axhline(0, color="#888", lw=1, ls=":")
ax.axhspan(-1.75, 1.75, color="#f1c40f", alpha=0.15)
ax.text(9.7, 0.05, "单边 taker 费 ≈1.75 点", fontsize=7.5, ha="right", color="#8a6d00")
ax.set_xlabel("事件后经过秒数")
ax.set_ylabel("Up token mid 累计变化（概率点）")
ax.set_title("追赶是真实的，但只有 1.5~2 个概率点")
ax.legend(fontsize=8.5)
ax.grid(alpha=0.25, ls="--")
fig.tight_layout()
fig.savefig(OUT / "fig_event_catchup.png", bbox_inches="tight")
plt.close(fig)

# ---- 图 3：时差交易 EV
fig, ax = plt.subplots(figsize=(7.6, 4.3))
for (q, side), c in zip([(0.02, "急涨"), (0.02, "急跌"), (0.005, "急涨"), (0.005, "急跌")],
                        ["#1a7f37", "#c0392b", "#7fb98a", "#e08a7a"]):
    t = ev_tr[(np.isclose(ev_tr["quantile"], q)) & (ev_tr["side"] == side)].sort_values("hold_s")
    if t.empty:
        continue
    lab = f"{side}（阈值 {'2%' if q == 0.02 else '0.5%'} 分位）"
    ax.plot(t["hold_s"], t["ev"], "o-", color=c, lw=1.6, ms=4.5, label=lab)
ax.axhline(0, color="#c0392b", lw=1.3, ls=":")
ax.set_xlabel("持有秒数（买 ask，卖 bid，双边 taker 费）")
ax.set_ylabel("净 EV（美元/股）")
ax.set_title("扣掉价差与手续费后，每条曲线都在 −0.03 以下")
ax.legend(fontsize=7.8)
ax.grid(alpha=0.25, ls="--")
fig.tight_layout()
fig.savefig(OUT / "fig_lag_trade_ev.png", bbox_inches="tight")
plt.close(fig)

print("图已保存：", [p.name for p in sorted(OUT.glob("fig_*.png"))])
