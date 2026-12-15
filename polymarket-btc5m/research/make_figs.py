"""生成报告用图：特征重要性、阈值-胜率/EV、单特征分桶命中率。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data_probe" / ".pylibs"))
try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
except Exception:  # noqa: BLE001
    pass

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FONT = Path(r"C:\Windows\Fonts\msyh.ttc")
CJK = False
if FONT.exists():
    try:
        fm.fontManager.addfont(str(FONT))
        plt.rcParams["font.family"] = "Microsoft YaHei"
        plt.rcParams["axes.unicode_minus"] = False
        CJK = True
    except Exception:  # noqa: BLE001
        pass
if not CJK:
    plt.rcParams["axes.unicode_minus"] = False


def L(zh: str, en: str) -> str:
    return zh if CJK else en


ML = ROOT / "data_source_probe" / "ml"
imp = pd.read_csv(ML / "importance_a2.csv").head(12)
thr = pd.read_csv(ML / "threshold_a2.csv").dropna(subset=["ev"])
PMAX = 0.378

# ---------- 图1：特征重要性 ----------
d = imp.iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 5.2), dpi=160)
colors = ["#c0392b" if f == "mid" else "#2c6fbb" for f in d.feat]
vals = d.gain_pct.to_numpy() * 100
ax.barh(d.feat, vals, color=colors, height=0.68)
for y, (g, s) in enumerate(zip(vals, d.split)):
    ax.text(g + 0.6, y, f"{g:.1f}%  ({s} splits)", va="center", fontsize=8.5, color="#333")
ax.set_xlabel(L("LightGBM gain 占比（%）", "gain share (%)"))
ax.set_title(L("A2 特征重要性：mid（触发时价格水平）独占 47%", "A2 feature importance"), fontsize=11)
ax.set_xlim(0, vals.max() * 1.32)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(ML / "fig_importance_a2.png")
plt.close(fig)

# ---------- 图2：阈值 → 命中率 / 净EV ----------
fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4), dpi=160)
ax = axes[0]
hit = thr.prec.to_numpy() * 100
ax.plot(thr.thr, hit, "o-", color="#2c6fbb", label=L("实测命中率", "hit rate"))
ax.axhline(33.3, ls="--", color="#e67e22", lw=1.2, label=L("毛盈亏平衡 33.3%", "gross breakeven 33.3%"))
ax.axhline(47.0, ls=":", color="#c0392b", lw=1.2, label=L("扣费后盈亏平衡 ≈47%", "net breakeven ≈47%"))
for x, y, n in zip(thr.thr, hit, thr.n):
    ax.annotate(f"n={int(n)}", (x, y), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=7.5)
ax.axvline(PMAX, ls="-", color="#c0392b", lw=1, alpha=0.5)
ax.annotate(L("模型最大概率 0.378\n→ P≥0.5 没有任何样本", "max prob 0.378"), xy=(PMAX, 24.0),
            xytext=(0.40, 27.0), fontsize=8, color="#c0392b")
ax.set_xlim(-0.02, 0.80)
ax.set_ylim(20, 52)
ax.set_xlabel(L("概率阈值 P ≥", "probability threshold"))
ax.set_ylabel(L("实际命中率（%）", "hit rate (%)"))
ax.set_title(L("阈值越高胜率越高，但仍低于扣费平衡线", "higher threshold → higher hit rate"), fontsize=10)
ax.legend(fontsize=7.5, loc="upper left")

ax = axes[1]
err = np.vstack([thr.ev - thr.lo, thr.hi - thr.ev])
ax.errorbar(thr.thr, thr.ev, yerr=err, fmt="o-", color="#8e44ad", capsize=3,
            label=L("净 EV/股（95%CI）", "net EV per share"))
ax.axhline(0, color="#333", lw=1)
ax.axvline(PMAX, ls="-", color="#c0392b", lw=1, alpha=0.5)
ax.set_xlim(-0.02, 0.80)
ax.set_xlabel(L("概率阈值 P ≥", "probability threshold"))
ax.set_ylabel(L("净 EV（美元/股）", "net EV (USD/share)"))
ax.set_title(L("全区间净 EV 为负；只有 P≥0.35 的上沿刚碰到 0", "net EV negative everywhere"), fontsize=10)
ax.legend(fontsize=7.5, loc="lower left")
for s in ("top", "right"):
    axes[0].spines[s].set_visible(False)
    axes[1].spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(ML / "fig_threshold_a2.png")
plt.close(fig)

# ---------- 图3：单特征分桶命中率 ----------
feat = pd.read_parquet(ML / "feat_a2.parquet")
cols = [("mid", L("触发时价格 mid", "trigger price mid")),
        ("n_tr_60s", L("60s 成交笔数", "trades in 60s")),
        ("sell_ratio_60s", L("卖方主动占比", "seller-initiated share")),
        ("dump_60s", L("60s 跌幅（点）", "60s drop (pts)")),
        ("sec_from_open", L("距离开盘秒数", "sec from open"))]
fig, axes = plt.subplots(1, len(cols), figsize=(15.5, 3.9), dpi=160)
for ax, (c, title) in zip(axes, cols):
    x = pd.DataFrame({"v": feat[c], "y": feat.label}).dropna()
    x["b"] = pd.qcut(x.v, 5, labels=False, duplicates="drop")
    g = x.groupby("b").agg(hit=("y", "mean"), lo=("v", "min"), hi=("v", "max"))
    ax.bar(g.index, g.hit * 100, color="#2c6fbb", width=0.7)
    ax.axhline(33.3, ls="--", color="#e67e22", lw=1)
    ax.set_xticks(g.index)
    ax.set_xticklabels([f"{a:.2f}\n{a2:.2f}" if abs(a2) < 1 else f"{a:.0f}\n{a2:.0f}"
                        for a, a2 in zip(g.lo, g.hi)], fontsize=6.5)
    ax.set_title(title, fontsize=9)
    ax.set_ylim(0, 45)
    if c == "mid":
        ax.set_ylabel(L("命中率 %", "hit %"))
    for i, v in zip(g.index, g.hit * 100):
        ax.text(i, v + 0.8, f"{v:.0f}", ha="center", fontsize=7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
fig.suptitle(L("单特征五分位 → 先摸 +0.20 的命中率（橙色虚线 33.3% 为 2:1 毛平衡）",
               "hit rate by feature quintile (dashed = breakeven)"), fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(ML / "fig_feature_bins_a2.png")
plt.close(fig)
print("图已保存：", sorted(p.name for p in ML.glob("fig_*.png")), "| CJK:", CJK)
