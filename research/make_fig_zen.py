import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data_probe" / ".pylibs"))
try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
except Exception:  # noqa: BLE001
    pass

import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

for f in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"):
    if Path(f).exists():
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

DS = ROOT / "data_source_probe"
imp = pd.read_csv(DS / "zen" / "importance.csv", index_col=0)["pct"].head(10)[::-1]

fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.3), gridspec_kw={"width_ratios": [1.15, 0.85, 1.15]})

ax = axes[0]
colors = ["#c0392b" if n.startswith(("ref_dd", "ref_ret", "mom", "mid_chg")) else "#2980b9" for n in imp.index]
ax.barh(imp.index, imp.values, color=colors, height=0.7)
ax.set_xlabel("LightGBM gain 占比（%）")
ax.set_title("前 10 特征：动量类主导，停滞类未进前五")
for y, v in enumerate(imp.values):
    ax.text(v + 0.25, y, f"{v:.1f}", va="center", fontsize=8.5)
ax.set_xlim(0, imp.max() * 1.22)
ax.grid(axis="x", alpha=0.25)

ax = axes[1]
folds = [0.555, 0.367, 0.485, 0.663, 0.551]
ax.bar(range(1, 6), folds, color=["#2980b9" if v >= 0.5 else "#c0392b" for v in folds], width=0.62)
ax.axhline(0.5, color="#444", ls="--", lw=1.2)
ax.set_ylim(0.30, 0.72)
ax.set_xticks(range(1, 6))
ax.set_xlabel("按市场的折号")
ax.set_ylabel("AUC")
ax.set_title("组外 AUC 均值 0.524，波动比信号大")
for i, v in enumerate(folds):
    ax.text(i + 1, v + 0.012, f"{v:.3f}", ha="center", fontsize=8.5)
ax.grid(axis="y", alpha=0.25)

ax = axes[2]
for f, lab, c in (("curve_fixed_0.1.csv", "固定 1.5:1（10% 仓位）", "#2980b9"),
                  ("curve_kelly_kelly.csv", "凯莉 + 动态出场", "#c0392b"),
                  ("curve_fixed_1.0.csv", "固定 1.5:1（全仓）", "#7f8c8d")):
    p = DS / "zen" / f
    if p.exists():
        s = pd.read_csv(p).iloc[:, 0].to_numpy()
        ax.plot(np.arange(1, len(s) + 1), s, label=lab, color=c, lw=1.8)
ax.axhline(1.0, color="#444", ls=":", lw=1)
ax.set_xlabel("累计成交笔数")
ax.set_ylabel("本金倍数")
ax.set_title("三条资金曲线都归零：凯莉只是把亏损摊得更慢")
ax.legend(fontsize=8.5)
ax.grid(alpha=0.25)

fig.tight_layout()
out = DS / "zen" / "fig_zen_ml.png"
fig.savefig(out, dpi=160, bbox_inches="tight")
print("保存 →", out)
