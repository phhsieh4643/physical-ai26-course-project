"""Chapter-6 (advanced task) figures for README_zh.md.

Usage (from the repo root): PYTHONPATH=report .venv/bin/python report/make_readme_ch6_figs.py
Writes report/figures/zh/ch6_*.png:
  ch6_direction.png  official-style success per instruction direction (seeds 42 + 7 pooled)
  ch6_loss.png       SmolVLA training loss (S5 continues from S4 at 30k steps)
Results are read from the rollout logs (logs/rollout_instruct_<name>_s<seed>.log -> jsonl).
"""
import json
import re
import sys
from pathlib import Path

sys.argv = sys.argv[:1]          # make_exp_figs (imported by make_review_figs) reads argv
import matplotlib.pyplot as plt  # noqa: E402

import make_review_figs as vf    # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, INK, INK2 = vf.BLUE, vf.ORANGE, vf.AQUA, vf.YELLOW, vf.INK, vf.INK2
MODELS = [("act", "ACT（不讀指令）"), ("smol", "SmolVLA S0"), ("S4_30k", "SmolVLA S4"), ("S5_10k", "SmolVLA S5")]


def jsonl(name, seed):
    log = Path(f"logs/rollout_instruct_{name}_s{seed}.log").read_text(errors="ignore")
    return re.findall(r"outputs/rollout/[0-9-]+\.jsonl", log)[-1]


def per_direction(name):
    """{'blue_on_pink': [ok, n], 'pink_on_blue': [ok, n]} over seeds 42 and 7."""
    out = {"blue_on_pink": [0, 0], "pink_on_blue": [0, 0]}
    for seed in (42, 7):
        for line in open(jsonl(name, seed)):
            r = json.loads(line)
            if r.get("type") != "episode":
                continue
            t = r["instruction"].lower()
            d = "blue_on_pink" if t.index("blue") < t.index("pink") else "pink_on_blue"
            out[d][0] += r["status"] == "succeeded"
            out[d][1] += 1
    return out


def direction():
    fig, ax = plt.subplots(figsize=(6.6, 3.3), dpi=200)
    w = 0.36
    for i, (key, _) in enumerate(MODELS):
        res = per_direction(key)
        for j, (d, color, label) in enumerate([("blue_on_pink", BLUE, "藍疊粉"), ("pink_on_blue", ORANGE, "粉疊藍")]):
            ok, n = res[d]
            x = i + (j - 0.5) * (w + 0.03)
            ax.bar(x, 100 * ok / n, w, color=color, label=label if i == 0 else None, zorder=2)
            ax.annotate(f"{100 * ok / n:.0f}%", (x, 100 * ok / n), textcoords="offset points", xytext=(0, 3),
                        ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels([m[1] for m in MODELS], fontsize=8.5)
    ax.set_ylim(0, 108)
    ax.set_ylabel("官方式成功率（%）", fontsize=8.5, color=INK2)
    ax.set_title("進階題：各指令方向的成功率（種子 42、7 合計，各 200 回合）", fontsize=9.5, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    vf.style(ax)
    vf.save(fig, "ch6_direction.png")


def parse_loss(path, offset=0):
    text = Path(path).read_text(errors="ignore").replace("\r", "\n")
    losses = [float(m.group(1)) for m in re.finditer(r"step:\S+.*?loss:([\d.]+)", text)]
    return [offset + 200 * (i + 1) for i in range(len(losses))], losses  # --log_freq=200


def loss():
    fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=200)
    for f, label, color, off in [("train_smolvla_instruct", "S0：指令資料集", BLUE, 0),
                                 ("train_smolvla_S1_aug", "S1：S0＋影像資料增強", YELLOW, 0),
                                 ("train_smolvla_S4_dart", "S4：指令修正資料集", ORANGE, 0),
                                 ("train_smolvla_S5", "S5：自 S4 3 萬步接續（S5 資料集）", AQUA, 30000)]:
        s, l = parse_loss(f"logs/{f}.log", off)
        ax.plot(s, l, color=color, lw=1.6, label=label, solid_capstyle="round")
    ax.set_yscale("log")
    ax.set_xlabel("訓練步數", fontsize=8.5, color=INK2)
    ax.set_ylabel("訓練損失（對數刻度）", fontsize=8.5, color=INK2)
    ax.set_title("SmolVLA 的訓練損失（flow matching 損失）", fontsize=9.5, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=7.5)
    vf.style(ax, grid="both")
    vf.save(fig, "ch6_loss.png")


if __name__ == "__main__":
    direction()
    loss()
