"""Trade tape 结论图：左=AUC 阶梯，右=可成交规模上的 EV。"""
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
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
import numpy as np  # noqa: E402

for fp in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"):
    if Path(fp).exists():
        font_manager.fontManager.addfont(fp)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

OUT = ROOT / "data_source_probe" / "zen"
fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))

# ---------------- 左：AUC 阶梯
ax = axes[0]
items = [
    ("订单簿快照 · BTC 5m", 0.450, "#c0392b"),
    ("订单簿快照 + ML · BTC 5m", 0.524, "#e67e22"),
    ("订单簿 + ML · 15m 多币", 0.616, "#95a5a6"),
    ("逐笔成交 · 全样本", 0.719, "#1f77b4"),
    ("逐笔成交 · 前 3 分钟", 0.692, "#1f77b4"),
    ("逐笔成交 · 时间外推", 0.655, "#2e7d32"),
]
names = [i[0] for i in items][::-1]
vals = [i[1] for i in items][::-1]
cols = [i[2] for i in items][::-1]
ax.barh(names, vals, color=cols, height=0.6)
for y, v in enumerate(vals):
    ax.text(v + 0.006, y, f"{v:.3f}", va="center", fontsize=9)
ax.axvline(0.5, color="#666", ls="--", lw=1)
ax.text(0.503, 5.45, "随机 = 0.5", fontsize=8, color="#666")
ax.set_xlim(0.40, 0.80)
ax.set_xlabel("组外 AUC（纯 BTC 5 分钟市场）")
ax.set_title("逐笔成交是分水岭：0.45 → 0.72")

# ---------------- 右：EV 与可成交规模
ax = axes[1]
bands = ["<20 股", "20–100 股", "100–300 股", ">300 股"]
ev1 = [0.0142, 0.0211, 0.0117, -0.0041]
ev2 = [-0.0058, 0.0011, -0.0083, -0.0241]
x = np.arange(len(bands))
ax.bar(x - 0.19, ev1, 0.36, label="每边 1 tick 价差", color="#2e7d32")
ax.bar(x + 0.19, ev2, 0.36, label="每边 2 tick 价差", color="#c0392b")
for i, (a, b) in enumerate(zip(ev1, ev2)):
    for off, v in ((-0.19, a), (0.19, b)):
        ax.text(i + off, v + (0.0009 if v >= 0 else -0.0016), f"{v:+.4f}", ha="center", fontsize=7.5)
ax.axhline(0, color="#333", lw=1)
ax.set_xticks(x)
ax.set_xticklabels(bands)
ax.set_xlabel("信号时刻过去 5 秒的卖侧成交量（≈ 你能吃到的规模）")
ax.set_ylabel("净 EV / 份（双边手续费后）")
ax.set_title("正 EV 只存在于几十股的小规模上")
ax.legend(fontsize=8, frameon=False)
ax.set_ylim(-0.030, 0.026)

fig.tight_layout()
p = OUT / "fig_tape.png"
fig.savefig(p, dpi=150, bbox_inches="tight")
print("保存 →", p)
