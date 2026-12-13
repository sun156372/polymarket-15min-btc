"""B+C 三张图：盈亏比网格、命中率 vs 平衡点、模型过滤后的 EV。"""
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

for f in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/simhei.ttf"):
    if Path(f).exists():
        fm.fontManager.addfont(f)
plt.rcParams["font.family"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150

OUT = ROOT / "data_source_probe" / "ml"

GRID = {  # m -> {R: (hit, be, ev)}
    0.50: {0.05: (62.9, 66.7, -0.0120), 0.10: (57.8, 66.7, -0.0203), 0.15: (52.3, 66.7, -0.0339)},
    0.75: {0.05: (53.6, 57.1, -0.0142), 0.10: (46.0, 57.1, -0.0288), 0.15: (42.9, 57.1, -0.0402)},
    1.00: {0.05: (44.2, 50.0, -0.0188), 0.10: (39.6, 50.0, -0.0314), 0.15: (36.5, 50.0, -0.0446)},
    1.50: {0.05: (32.5, 40.0, -0.0251), 0.10: (30.3, 40.0, -0.0374), 0.15: (27.8, 40.0, -0.0518)},
    2.00: {0.05: (26.6, 33.3, -0.0272), 0.10: (25.3, 33.3, -0.0385), 0.15: (22.8, 33.3, -0.0547)},
}
TAKER = {0.75: -0.0442, 1.00: -0.0485, 1.50: -0.0519, 2.00: -0.0557}
FILT = {
    "R=0.05（止盈 +0.05 / 止损 -0.05）": [(0.0, 45.5, 50.0, -0.0173, 0.0046), (0.40, 49.8, 50.0, -0.0139, 0.0061),
                                        (0.45, 54.1, 50.0, -0.0097, 0.0096), (0.50, 58.7, 50.0, -0.0039, 0.0166)],
    "R=0.10（止盈 +0.10 / 止损 -0.10）": [(0.0, 40.3, 50.0, -0.0302, 0.0079), (0.40, 47.4, 50.0, -0.0228, 0.0122),
                                        (0.45, 45.2, 50.0, -0.0300, 0.0179), (0.50, 53.3, 50.0, -0.0141, 0.0322)],
}

# ---- 图 1：盈亏比网格 EV
fig, ax = plt.subplots(figsize=(7.6, 4.3))
colors = {0.05: "#2f6db5", 0.10: "#e07b39", 0.15: "#7a5fa8"}
for R, c in colors.items():
    xs = sorted(GRID)
    ys = [GRID[m][R][2] for m in xs]
    ax.plot(xs, ys, "o-", color=c, lw=1.8, ms=6, label=f"止损 R={R:.2f}（止盈 {R:.2f}×m）")
xs = sorted(TAKER)
ax.plot(xs, [TAKER[m] for m in xs], "s--", color="#9aa0a6", lw=1.4, ms=5, label="Taker 吃单 R=0.10（对照）")
ax.axhline(0, color="#c0392b", lw=1.2, ls=":")
ax.set_xlabel("盈亏比 m（止盈 = m × 止损）")
ax.set_ylabel("净 EV（美元/股）")
ax.set_title("Maker + 任意盈亏比：15 个格子全部为负")
ax.set_xticks(sorted(GRID))
ax.set_xticklabels(["0.5:1", "0.75:1", "1:1", "1.5:1", "2:1"])
ax.legend(fontsize=8, loc="lower left")
ax.grid(alpha=0.25, ls="--")
fig.tight_layout()
fig.savefig(OUT / "fig_bc_grid.png", bbox_inches="tight")
plt.close(fig)

# ---- 图 2：命中率 vs 平衡点
fig, ax = plt.subplots(figsize=(7.0, 4.2))
xs = sorted(GRID)
hit = [GRID[m][0.05][0] for m in xs]
be = [GRID[m][0.05][1] for m in xs]
ax.plot(xs, hit, "o-", color="#2f6db5", lw=1.8, ms=6, label="实际命中率（R=0.05）")
ax.plot(xs, be, "s--", color="#c0392b", lw=1.4, ms=5, label="盈亏平衡所需命中率")
for x, a, b in zip(xs, hit, be):
    ax.annotate(f"{a-b:+.1f}pp", (x, (a + b) / 2), textcoords="offset points", xytext=(12, 0),
                fontsize=8, color="#555")
ax.set_xlabel("盈亏比 m")
ax.set_ylabel("命中率（%）")
ax.set_title("盈亏比越小、越接近平衡，但始终差 3.5~7.5 个百分点")
ax.set_xticks(xs)
ax.set_xticklabels(["0.5:1", "0.75:1", "1:1", "1.5:1", "2:1"])
ax.legend(fontsize=8)
ax.grid(alpha=0.25, ls="--")
fig.tight_layout()
fig.savefig(OUT / "fig_bc_breakeven.png", bbox_inches="tight")
plt.close(fig)

# ---- 图 3：模型过滤
fig, ax = plt.subplots(figsize=(7.4, 4.3))
for (name, rows), c in zip(FILT.items(), ("#2f6db5", "#e07b39")):
    x = [r[0] for r in rows]
    y = [r[3] for r in rows]
    e = [r[4] for r in rows]
    ax.errorbar(x, y, yerr=e, fmt="o-", color=c, lw=1.8, ms=6, capsize=3, label=name)
    for r in rows:
        ax.annotate(f"{r[1]:.0f}%", (r[0], r[3]), textcoords="offset points", xytext=(0, -14),
                    fontsize=7.5, color=c, ha="center")
ax.axhline(0, color="#c0392b", lw=1.2, ls=":")
ax.set_xlabel("模型概率阈值 P ≥")
ax.set_ylabel("净 EV（美元/股，95% CI）")
ax.set_title("模型过滤确实抬升命中率，但扣费后只摸到 0 附近")
ax.legend(fontsize=8)
ax.grid(alpha=0.25, ls="--")
fig.tight_layout()
fig.savefig(OUT / "fig_bc_filter.png", bbox_inches="tight")
plt.close(fig)

print("图已保存：", [p.name for p in sorted(OUT.glob("fig_bc_*.png"))])
