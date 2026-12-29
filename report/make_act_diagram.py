"""ACT 架構示意圖（README_zh 圖 2-1）。用法：.venv/bin/python report/make_act_diagram.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

for fam in ["Noto Sans CJK TC", "Noto Sans CJK JP", "Noto Sans CJK SC", "AR PL UMing TW", "WenQuanYi Zen Hei"]:
    if any(f.name == fam for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = fam
        break

INK, INK2 = "#1f2328", "#59636e"
TRAIN = "#fdf1dc"; SHARED = "#e8f0fb"; IO = "#f3f4f6"

fig, ax = plt.subplots(figsize=(11, 4.6), dpi=200)
ax.set_xlim(0, 110); ax.set_ylim(0, 46); ax.axis("off")

def box(x, y, w, h, text, fc, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                fc=fc, ec="#8c959f", lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9, color=INK, linespacing=1.6,
            fontweight="bold" if bold else "normal")

def arrow(x0, y0, x1, y1, dashed=False):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.0, ls="--" if dashed else "-",
                                shrinkA=0, shrinkB=0))

# training-only region
ax.add_patch(FancyBboxPatch((1, 29), 63, 17, boxstyle="round,pad=0.2,rounding_size=1.5",
                            fc="none", ec="#d4a72c", lw=1.0, ls="--"))
ax.text(2.5, 44.2, "只在訓練時使用", fontsize=8.5, color="#9a6700")
box(3, 37.5, 15, 4.5, "示範動作序列 $a_{1:T}$", IO)
box(3, 30.5, 15, 4.5, "關節狀態 $s$", IO)
box(22, 33, 13, 6, "CVAE 編碼器\n（Transformer）", TRAIN)
box(39, 33.75, 7.5, 4.5, "$\\mu,\\ \\sigma$", TRAIN)
box(50.5, 33, 12, 6, "重新參數化取樣\n$z=\\mu+\\sigma\\odot\\epsilon$", TRAIN)
arrow(18.3, 39.7, 21.7, 37); arrow(18.3, 32.7, 21.7, 35); arrow(35.3, 36, 38.7, 36); arrow(46.8, 36, 50.2, 36)
ax.text(42.75, 31.0, "與 $\\mathcal{N}(0, I)$ 計算 KL 損失", ha="center", fontsize=8, color=INK2)
ax.text(56.5, 31.0, "$\\epsilon\\sim\\mathcal{N}(0, I)$", ha="center", fontsize=8, color=INK2)

# latent
box(69.5, 33.75, 16.5, 4.5, "潛在變數 $z$（32 維）", SHARED)
arrow(62.8, 36, 69.2, 36)
box(90, 37.5, 16, 4.5, "推論時：$z=0$", "#e3f4ea")
ax.annotate("", xy=(86.3, 37.2), xytext=(89.7, 39.7),
            arrowprops=dict(arrowstyle="-|>", color="#1a7f37", lw=1.1, ls="--", shrinkA=0, shrinkB=0))

# shared path
box(3, 20, 15, 5, "正面相機畫面", IO)
box(3, 12, 15, 5, "腕部相機畫面", IO)
box(3, 3, 15, 5, "關節狀態 $s$", IO)
box(21.5, 15.5, 20, 6, "ResNet-18（共享權重）\n各相機分別擷取特徵", SHARED)
box(24, 3, 16, 5, "線性投影", SHARED)
box(70.5, 24, 14, 5, "線性投影", SHARED)
arrow(18.3, 22.5, 21.2, 19.5); arrow(18.3, 14.5, 21.2, 17.5); arrow(18.3, 5.5, 23.7, 5.5)
arrow(77.5, 33.45, 77.5, 29.3)
box(52, 10, 14, 9, "Transformer\n編碼器\n（4 層，512 維）", SHARED, bold=True)
arrow(41.8, 18.5, 51.7, 15.5); arrow(40.3, 5.5, 51.7, 12); arrow(77.5, 23.7, 66.3, 17.5)
box(71, 10, 14, 9, "Transformer\n解碼器\n（1 層）", SHARED, bold=True)
arrow(66.3, 14.5, 70.7, 14.5)
box(90, 10, 18, 9, "未來 100 個控制步\n的動作 $\\hat{a}_{1:T}$\n（每步 8 維）", IO)
arrow(85.3, 14.5, 89.7, 14.5)
ax.text(99, 7.2, "與 $a_{1:T}$ 計算 L1 損失", ha="center", fontsize=8, color=INK2)

fig.savefig("report/figures/zh/fig03_act_architecture.png", bbox_inches="tight", facecolor="white")
print("saved")
