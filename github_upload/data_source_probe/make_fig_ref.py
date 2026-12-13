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
d = pd.read_parquet(DS / "a2" / "mismatch.parquet")
print(f"样本 {len(d):,} 秒")

fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6))

ax = axes[0]
q = d.dropna(subset=["dp60", "dmod60"])
ax.hexbin(q["dmod60"], q["dp60"], gridsize=45, cmap="Blues", mincnt=1, linewidths=0)
lim = 0.55
ax.plot([-lim, lim], [-lim, lim], "--", color="#c0392b", lw=1.4, label="完全按模型定价（45°）")
sl, ic = np.polyfit(q["dmod60"], q["dp60"], 1)
xs = np.array([-lim, lim])
ax.plot(xs, sl * xs + ic, color="#e67e22", lw=2, label=f"实测拟合 斜率={sl:.2f}")
ax.set_xlim(-lim, lim)
ax.set_ylim(-lim, lim)
ax.set_xlabel("模型公允价值 60s 变化（Φ(z) 定价）")
ax.set_ylabel("实测赔率 60s 变化")
ax.set_title("赔率只跟着模型走一半：不是滞后，是另一套定价尺度")
ax.legend(loc="upper left", fontsize=8.5)
ax.grid(alpha=0.25)

ax = axes[1]
f = d.dropna(subset=["fwd", "dp60", "dmod60"]).copy()
f = f[f["price"].between(0.05, 0.95)]
f["mis"] = f["dp60"] - f["dmod60"]
f["bucket"] = pd.qcut(f["mis"], 5, labels=False, duplicates="drop")
g = f.groupby("bucket").agg(mis=("mis", "median"), fwd=("fwd", "mean"), n=("fwd", "size"))
colors = ["#2980b9" if v >= 0 else "#c0392b" for v in g["fwd"]]
ax.bar(range(len(g)), g["fwd"] * 100, color=colors, width=0.62)
ax.axhline(0, color="#444", lw=1)
ax.set_xticks(range(len(g)))
ax.set_xticklabels([f"Q{i+1}\n{g['mis'].iloc[i]:+.2f}" for i in range(len(g))], fontsize=8)
ax.set_xlabel("按「实测 − 模型」错配程度分组（越左越被低估）")
ax.set_ylabel("之后 60 秒赔率变化（百分点 pp）")
ax.set_title("错配之后没有回补：被压低的一侧没有反弹")
for i, v in enumerate(g["fwd"] * 100):
    ax.text(i, v + (0.06 if v >= 0 else -0.16), f"{v:+.2f}pp", ha="center", fontsize=8.5)
ax.grid(axis="y", alpha=0.25)
ax.set_ylim(min(g["fwd"] * 100) - 0.30, max(g["fwd"] * 100) + 0.35)
ax.text(0.03, 0.08, "若向模型回补，Q1 应约 +20pp", transform=ax.transAxes, fontsize=8.5, color="#c0392b", bbox={"facecolor": "white", "edgecolor": "#f5b7b1", "boxstyle": "round,pad=0.35"})

fig.tight_layout()
out = DS / "ml" / "fig_ref_mismatch.png"
fig.savefig(out, dpi=160, bbox_inches="tight")
print("保存 →", out)
