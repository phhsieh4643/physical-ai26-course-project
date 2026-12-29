"""SmolVLA 架構示意圖（README_zh 第 6 章）。用法：.venv/bin/python report/make_smolvla_diagram.py

依 LeRobot 0.4.4 的 SmolVLA 實作與本研究的設定（smolvla_S4_dart 的 config.json）繪製：
SmolVLM2-500M 的前 16 層、每張影像 64 個視覺 token、動作專家 16 層（720 維）、偶數層 self-attention、
奇數層 cross-attention（self_attn_every_n_layers=2）、chunk 50、flow matching 推論 10 步。
"""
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
TRAIN = "#fdf1dc"; FROZEN = "#e8f0fb"; IO = "#f3f4f6"

fig, ax = plt.subplots(figsize=(11, 5.2), dpi=200)
ax.set_xlim(0, 110); ax.set_ylim(-3, 50); ax.axis("off")


def box(x, y, w, h, text, fc, bold=False, fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                fc=fc, ec="#8c959f", lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, linespacing=1.6,
            fontweight="bold" if bold else "normal")


def arrow(x0, y0, x1, y1, dashed=False, color=INK2):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.0, ls="--" if dashed else "-",
                                shrinkA=0, shrinkB=0))


# inputs
box(2, 40, 15, 4.5, "正面相機畫面", IO)
box(2, 33, 15, 4.5, "腕部相機畫面", IO)
box(2, 23, 15, 5.5, "文字指令\n（pick up the …）", IO)
box(2, 14, 15, 4.5, "關節狀態 $s$（9 維）", IO)
# prefix encoders
box(21, 34.5, 20, 8.5, "SigLIP 視覺編碼器\n＋pixel shuffle\n每張影像 64 個 token", FROZEN)
box(21, 23, 20, 5.5, "tokenizer＋詞嵌入\n最多 48 個 token", FROZEN)
box(21, 13.5, 20, 5.5, "補零至 32 維＋線性投影\n1 個 token", TRAIN)
arrow(17.3, 42.2, 20.7, 40.5); arrow(17.3, 35.2, 20.7, 37)
arrow(17.3, 25.75, 20.7, 25.75); arrow(17.3, 16.25, 20.7, 16.25)
# VLM
box(46, 12.5, 16, 31, "SmolVLM2\n語言模型\n（前 16 層，\n960 維）", FROZEN, bold=True)
arrow(41.3, 38.75, 45.7, 34); arrow(41.3, 25.75, 45.7, 27.5); arrow(41.3, 16.25, 45.7, 20)
ax.text(54, 10.3, "前綴：影像、指令、狀態", ha="center", fontsize=8, color=INK2)
# action expert
box(72, 12.5, 17, 31, "", TRAIN)
ax.text(80.5, 31, "動作專家\n（16 層，720 維）", ha="center", va="center", fontsize=9, color=INK, fontweight="bold",
        linespacing=1.6)
ax.text(80.5, 21, "偶數層：self-attention\n奇數層：cross-attention", ha="center", va="center", fontsize=8,
        color=INK, linespacing=1.6)
for y in (38, 30, 22):
    arrow(62.3, y, 71.7, y)
ax.text(67, 39.2, "各層的\nkey／value", ha="center", va="bottom", fontsize=7.5, color=INK2, linespacing=1.3)
# noisy action input
box(44.5, 0.5, 18, 6, "雜訊動作 $x_\\tau$（50 × 32）\n與時間 $\\tau$", IO, fs=8.5)
box(72, 0.5, 17, 6, "動作投影＋時間嵌入\n（MLP）", TRAIN, fs=8.5)
arrow(62.8, 3.5, 71.7, 3.5); arrow(80.5, 6.8, 80.5, 12.2)
ax.text(54, -2.6, "訓練：$x_\\tau=\\tau\\epsilon+(1-\\tau)a$，$\\epsilon\\sim\\mathcal{N}(0, I)$", ha="center",
        fontsize=8, color=INK2)
# outputs
box(93, 30, 15.5, 7, "速度場 $v_\\theta$\n（50 步 × 32 維）", IO)
arrow(89.3, 33.5, 92.7, 33.5)
ax.text(100.75, 27.3, "訓練：與 $u=\\epsilon-a$\n計算均方誤差", ha="center", va="top", fontsize=8, color=INK2,
        linespacing=1.4)
box(93, 9.5, 15.5, 8.5, "推論：自 $x_1=\\epsilon$ 起\n以 Euler 法積分 10 步\n$x \\leftarrow x-0.1\\,v_\\theta$",
    "#e3f4ea", fs=8.5)
arrow(100.75, 21.2, 100.75, 18.3, dashed=True, color="#1a7f37")
box(93, 0.5, 15.5, 5.5, "未來 50 步的動作\n（取前 8 維）", IO, fs=8.5)
arrow(100.75, 9.2, 100.75, 6.3, color="#1a7f37")
# legend
for i, (fc, lab) in enumerate([(FROZEN, "凍結（使用預訓練權重）"), (TRAIN, "訓練")]):
    ax.add_patch(FancyBboxPatch((2 + i * 22, 47), 3, 1.8, boxstyle="round,pad=0.1,rounding_size=0.4",
                                fc=fc, ec="#8c959f", lw=0.8))
    ax.text(6 + i * 22, 47.9, lab, va="center", fontsize=8.5, color=INK)

fig.savefig("report/figures/zh/fig04_smolvla_architecture.png", bbox_inches="tight", facecolor="white")
print("saved")
