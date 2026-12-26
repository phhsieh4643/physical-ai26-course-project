"""English architecture diagrams for the report (Fig. 3: ACT, Fig. 4: SmolVLA).

Same layout as make_act_diagram.py and make_smolvla_diagram.py (the Chinese versions), with English labels.
usage: .venv/bin/python report/make_arch_diagrams_en.py
outputs: report/figures/en/fig03_act_architecture.png, report/figures/en/fig04_smolvla_architecture.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

plt.rcParams.update({"font.family": "Liberation Sans", "mathtext.fontset": "dejavusans"})
OUT = Path("report/figures/en")
INK, INK2 = "#1f2328", "#59636e"
TRAIN = "#fdf1dc"; SHARED = "#e8f0fb"; FROZEN = SHARED; IO = "#f3f4f6"; INFER = "#e3f4ea"; GREEN = "#1a7f37"


def canvas(size, xlim, ylim):
    fig, ax = plt.subplots(figsize=size, dpi=300)
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.axis("off")

    def box(x, y, w, h, text, fc, bold=False, fs=9):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                    fc=fc, ec="#8c959f", lw=0.9))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, linespacing=1.5,
                fontweight="bold" if bold else "normal")

    def arrow(x0, y0, x1, y1, dashed=False, color=INK2, lw=1.0):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls="--" if dashed else "-",
                                    shrinkA=0, shrinkB=0))

    return fig, ax, box, arrow


def act():
    fig, ax, box, arrow = canvas((11, 4.6), (0, 110), (0, 46))
    # training-only region
    ax.add_patch(FancyBboxPatch((1, 29), 63, 17, boxstyle="round,pad=0.2,rounding_size=1.5",
                                fc="none", ec="#d4a72c", lw=1.0, ls="--"))
    ax.text(2.5, 44.2, "Training only", fontsize=8.5, color="#9a6700")
    box(3, 37.5, 15, 4.5, "Demo actions $a_{1:T}$", IO)
    box(3, 30.5, 15, 4.5, "Joint state $s$", IO)
    box(22, 33, 13, 6, "CVAE encoder\n(Transformer)", TRAIN)
    box(39, 33.75, 7.5, 4.5, "$\\mu,\\ \\sigma$", TRAIN)
    box(50.5, 33, 12, 6, "Reparameterize\n$z=\\mu+\\sigma\\odot\\epsilon$", TRAIN, fs=8.5)
    arrow(18.3, 39.7, 21.7, 37); arrow(18.3, 32.7, 21.7, 35); arrow(35.3, 36, 38.7, 36); arrow(46.8, 36, 50.2, 36)
    ax.text(42.75, 31.0, "KL loss to $\\mathcal{N}(0, I)$", ha="center", fontsize=8, color=INK2)
    ax.text(56.5, 31.0, "$\\epsilon\\sim\\mathcal{N}(0, I)$", ha="center", fontsize=8, color=INK2)
    # latent
    box(69.5, 33.75, 16.5, 4.5, "Latent $z$ (32-D)", SHARED)
    arrow(62.8, 36, 69.2, 36)
    box(90, 37.5, 16, 4.5, "Inference: $z=0$", INFER)
    arrow(89.7, 39.7, 86.3, 37.2, dashed=True, color=GREEN, lw=1.1)
    # shared path
    box(3, 20, 15, 5, "Front camera", IO)
    box(3, 12, 15, 5, "Wrist camera", IO)
    box(3, 3, 15, 5, "Joint state $s$", IO)
    box(21.5, 15.5, 20, 6, "ResNet-18 backbone\nshared by both cameras", SHARED)
    box(24, 3, 16, 5, "Linear projection", SHARED)
    box(70.5, 24, 14, 5, "Linear projection", SHARED)
    arrow(18.3, 22.5, 21.2, 19.5); arrow(18.3, 14.5, 21.2, 17.5); arrow(18.3, 5.5, 23.7, 5.5)
    arrow(77.5, 33.45, 77.5, 29.3)
    box(52, 10, 14, 9, "Transformer\nencoder\n(4 layers, 512-D)", SHARED, bold=True)
    arrow(41.8, 18.5, 51.7, 15.5); arrow(40.3, 5.5, 51.7, 12); arrow(77.5, 23.7, 66.3, 17.5)
    box(71, 10, 14, 9, "Transformer\ndecoder\n(1 layer)", SHARED, bold=True)
    arrow(66.3, 14.5, 70.7, 14.5)
    box(90, 10, 18, 9, "Actions $\\hat{a}_{1:T}$ for the\nnext 100 control steps\n(8-D per step)", IO)
    arrow(85.3, 14.5, 89.7, 14.5)
    ax.text(99, 7.2, "L1 loss to $a_{1:T}$", ha="center", fontsize=8, color=INK2)
    return fig


def smolvla():
    fig, ax, box, arrow = canvas((11, 5.2), (0, 110), (-3, 50))
    # inputs
    box(2, 40, 15, 4.5, "Front camera", IO)
    box(2, 33, 15, 4.5, "Wrist camera", IO)
    box(2, 23, 15, 5.5, "Text instruction\n(\"pick up the ...\")", IO)
    box(2, 14, 15, 4.5, "Joint state $s$ (9-D)", IO)
    # prefix encoders
    box(21, 34.5, 20, 8.5, "SigLIP vision encoder\n+ pixel shuffle\n64 tokens per image", FROZEN)
    box(21, 23, 20, 5.5, "Tokenizer + embedding\nup to 48 tokens", FROZEN)
    box(21, 12.5, 20, 7.5, "Zero-pad to 32-D\n+ linear projection\n1 token", TRAIN)
    arrow(17.3, 42.2, 20.7, 40.5); arrow(17.3, 35.2, 20.7, 37)
    arrow(17.3, 25.75, 20.7, 25.75); arrow(17.3, 16.25, 20.7, 16.25)
    # VLM
    box(46, 12.5, 16, 31, "SmolVLM2\nlanguage model\n(first 16 layers,\n960-D)", FROZEN, bold=True)
    arrow(41.3, 38.75, 45.7, 34); arrow(41.3, 25.75, 45.7, 27.5); arrow(41.3, 16.25, 45.7, 20)
    ax.text(54, 10.3, "Prefix: images, instruction, state", ha="center", fontsize=8, color=INK2)
    # action expert
    box(72, 12.5, 17, 31, "", TRAIN)
    ax.text(80.5, 31, "Action expert\n(16 layers, 720-D)", ha="center", va="center", fontsize=9, color=INK,
            fontweight="bold", linespacing=1.5)
    ax.text(80.5, 21, "Even layers:\nself-attention\nOdd layers:\ncross-attention", ha="center", va="center",
            fontsize=8, color=INK, linespacing=1.5)
    for y in (38, 30, 22):
        arrow(62.3, y, 71.7, y)
    ax.text(67, 39.2, "Keys / values\nof each layer", ha="center", va="bottom", fontsize=7.5, color=INK2,
            linespacing=1.3)
    # noisy action input
    box(44.5, 0.5, 18, 6, "Noisy actions $x_\\tau$\n(50 × 32) and time $\\tau$", IO, fs=8.5)
    box(72, 0.5, 17, 6, "Action projection +\ntime embedding (MLP)", TRAIN, fs=8.5)
    arrow(62.8, 3.5, 71.7, 3.5); arrow(80.5, 6.8, 80.5, 12.2)
    ax.text(54, -2.6, "Training: $x_\\tau=\\tau\\epsilon+(1-\\tau)a$, $\\epsilon\\sim\\mathcal{N}(0, I)$",
            ha="center", fontsize=8, color=INK2)
    # outputs
    box(93, 30, 15.5, 7, "Velocity field $v_\\theta$\n(50 steps × 32-D)", IO)
    arrow(89.3, 33.5, 92.7, 33.5)
    ax.text(100.75, 27.3, "Training: MSE\nto $u=\\epsilon-a$", ha="center", va="top", fontsize=8, color=INK2,
            linespacing=1.4)
    box(93, 8.5, 15.5, 10, "Inference: start at\n$x_1=\\epsilon$, then 10\nEuler steps\n$x \\leftarrow x-0.1\\,v_\\theta$",
        INFER, fs=8.5)
    arrow(100.75, 21.6, 100.75, 18.9, dashed=True, color=GREEN)
    box(93, 0.5, 15.5, 5.5, "Next 50 actions\n(first 8 dims)", IO, fs=8.5)
    arrow(100.75, 8.2, 100.75, 6.3, color=GREEN)
    # legend
    for i, (fc, lab) in enumerate([(FROZEN, "Frozen (pretrained weights)"), (TRAIN, "Trained")]):
        ax.add_patch(FancyBboxPatch((2 + i * 28, 47), 3, 1.8, boxstyle="round,pad=0.1,rounding_size=0.4",
                                    fc=fc, ec="#8c959f", lw=0.8))
        ax.text(6 + i * 28, 47.9, lab, va="center", fontsize=8.5, color=INK)
    return fig


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, make in (("fig03_act_architecture.png", act), ("fig04_smolvla_architecture.png", smolvla)):
        fig = make()
        fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.03, facecolor="white")
        plt.close(fig)
        print("saved", OUT / name)
