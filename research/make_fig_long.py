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

ZEN = ROOT / "data_source_probe" / "zen"
fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.0))

# (a) AUC 三种分组
ax = axes[0, 0]
labels = ["15m\n按市场", "15m\n按小时", "15m\n仅 BTC", "4h\n按市场", "4h\n按小时"]
vals = [0.616, 0.613, 0.450, 0.615, 0.541]
errs = [0.022, 0.025, 0.055, 0.073, 0.108]
cols = ["#2980b9", "#2980b9", "#c0392b", "#16a085", "#c0392b"]
ax.bar(range(5), vals, yerr=errs, color=cols, width=0.62, capsize=3)
ax.axhline(0.5, color="#444", ls="--", lw=1.2)
ax.axhline(0.6, color="#7f8c8d", ls=":", lw=1.2)
ax.set_xticks(range(5)); ax.set_xticklabels(labels, fontsize=9)
ax.set_ylim(0.30, 0.75); ax.set_ylabel("组外 AUC")
ax.set_title("0.62 是「跨币种」的，换成 BTC 就塌到 0.45")
for i, v in enumerate(vals):
    ax.text(i, v + errs[i] + 0.012, f"{v:.3f}", ha="center", fontsize=8.5)
ax.grid(axis="y", alpha=0.25)

# (b) 15m 重要性
ax = axes[0, 1]
imp = pd.read_csv(ZEN / "importance_15m.csv", index_col=0)["0"] if False else pd.read_csv(ZEN / "importance_15m.csv", index_col=0).iloc[:, 0]
imp = imp.head(8)[::-1]
colors = ["#c0392b" if n in ("ref_dd_open", "ref_ret_60", "mid_chg_10", "mom_div") else "#2980b9" for n in imp.index]
ax.barh(imp.index, imp.values, color=colors, height=0.68)
for y, v in enumerate(imp.values):
    ax.text(v + 0.2, y, f"{v:.1f}", va="center", fontsize=8.5)
ax.set_xlim(0, imp.max() * 1.22)
ax.set_xlabel("LightGBM gain 占比（%）")
ax.set_title("15m 前八特征：深度 + 现货动量，停滞仍不在前八")
ax.grid(axis="x", alpha=0.25)

# (c) 校准
ax = axes[1, 0]
pm = [0.223, 0.377, 0.499, 0.624, 0.785]
real = [0.373, 0.426, 0.508, 0.555, 0.649]
ax.plot([0.2, 0.85], [0.2, 0.85], ls="--", color="#888", lw=1.2, label="完美校准")
ax.plot(pm, real, "o-", color="#c0392b", lw=1.8, ms=6, label="实测")
for x, y in zip(pm, real):
    ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(6, -12), fontsize=8)
ax.set_xlabel("模型输出 P"); ax.set_ylabel("实际 60 秒上涨率")
ax.set_title("最高一档 P≈0.79，实际只有 0.65：系统性高估")
ax.legend(fontsize=8.5, loc="upper left"); ax.grid(alpha=0.25)

# (d) 资金曲线
ax = axes[1, 1]
for L, mode, lab, c in (("15m", "fixed", "15m 固定 1.5:1", "#2980b9"),
                        ("15m", "kelly", "15m 半凯莉+动态", "#c0392b"),
                        ("4h", "fixed", "4h 固定 1.5:1", "#16a085"),
                        ("4h", "kelly", "4h 半凯莉+动态", "#e67e22")):
    p = ZEN / f"curve_{L}_{mode}.csv"
    if p.exists():
        s = pd.read_csv(p).iloc[:, 0].to_numpy()
        ax.plot(np.arange(1, len(s) + 1), s, label=lab, color=c, lw=1.7)
ax.axhline(1.0, color="#444", ls=":", lw=1)
ax.set_xlabel("累计成交笔数"); ax.set_ylabel("本金倍数")
ax.set_title("四条曲线全部下行，凯莉只是把斜率压平")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

fig.tight_layout()
out = ZEN / "fig_long.png"
fig.savefig(out, dpi=160, bbox_inches="tight")
print("保存 →", out)
