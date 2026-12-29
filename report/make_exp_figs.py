"""Figures for the 12/18-19 experiments: step curves, 2x2 ablation, augmentation, official vs stable, loss.

Usage (from the repo root): .venv/bin/python report/make_exp_figs.py [zh|en]
Reads logs/exp_sim_lane2.log (+ earlier results written below) and logs/train_*.log.
Writes report/figures/zh/exp_*.png (zh, default) or report/figures/en/exp_*.png (en); the loss and ablation figures use the report names fig08_act_training_loss.png and data_distribution_ablation.png.
Colors: official = blue, stable = orange; in step/loss charts the color follows the dataset.
"""
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

NEW = "--new" in sys.argv  # new README (2026-12-23): Chinese dataset names, no codes
LANG = next((x for x in sys.argv[1:] if not x.startswith("--")), "zh")
if LANG == "zh":
    for fam in ("Noto Sans CJK TC", "Noto Sans Mono CJK TC", "Noto Serif CJK TC"):
        if any(f.name == fam for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = fam
            break
plt.rcParams["axes.unicode_minus"] = False
OUT = Path("report/figures/zh" if LANG == "zh" else "report/figures/en")

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
LOG_FREQ = 200

T = {
    "zh": dict(
        official="官方任務成功率", stable="第 14 秒堆疊成功率", step="訓練步數", rate="成功率（%）",
        steps_title="訓練步數與官方任務成功率（種子 42，各 100 回合）",
        final="完整補強模型（基準示範策略）", rel2="杯體對準模型（最終提交）",
        abl_title="資料集消融實驗：杯體位置 × 光照\n（各 250～251 筆、4 萬步；5 組評估種子，平均 ± 樣本標準差）",
        abl=["位置窄\n光照窄", "位置窄\n光照寬", "位置寬\n光照窄", "位置寬\n光照寬"],
        aug_title="影像資料增強的影響\n（寬位置範圍、各 250～251 筆、4 萬步；5 組評估種子，平均 ± 樣本標準差）",
        aug=["光照窄\n關閉增強", "光照窄\n開啟增強", "光照寬\n關閉增強", "光照寬\n開啟增強"],
        cmp_title="官方任務成功率與第 14 秒堆疊成功率（5 組評估種子，平均 ± 樣本標準差）",
        cmp=["完整補強", "完整補強\n（50 步）", "釋放策略", "釋放策略\n（50 步）", "杯體對準\n（最終提交）", "杯體對準\n（50 步）"],
        loss_title="訓練損失（L1 + 10 × KL，對數座標）", loss="訓練損失",
        loss_main="(a) 主要模型", loss_abl="(b) 資料集消融（關閉影像增強）", loss_aug="(c) 影像增強（虛線 = 開啟）",
        pending="評估中",
    ),
    "en": dict(
        official="official eval success", stable="stable after release", step="training step", rate="success rate (%)",
        steps_title="Training steps vs official success (100 episodes, seed 42)",
        final="act_cup_final (old release demos)", rel2="act_cup_rel2 (new release demos)",
        abl_title="Dataset ablation: position x lighting (250 demos, 40k steps; mean ± SD over 5 eval seeds)",
        abl=["pos narrow\nlight narrow", "pos narrow\nlight wide", "pos wide\nlight narrow", "pos wide\nlight wide"],
        aug_title="Image augmentation (wide position, 250 demos, 40k steps; mean ± SD, 5 eval seeds)",
        aug=["light narrow\nno aug", "light narrow\naug", "light wide\nno aug", "light wide\naug"],
        cmp_title="Official eval vs stable stack (mean ± SD over 5 eval seeds, 100 episodes each)",
        cmp=["final 60k", "final 60k\nh50", "rel 80k", "rel 80k\nh50", "rel2 80k\n(submitted)", "rel2 80k\nh50"],
        loss_title="Training loss (L1 + 10*KL, log scale)", loss="training loss",
        loss_main="main models", loss_abl="dataset ablation", loss_aug="image augmentation (dashed = on)",
        pending="pending",
    ),
}[LANG]


def lane_results():
    """name -> (official %, stable %) from the sim-lane log."""
    off, stab = {}, {}
    for line in Path("logs/exp_sim_lane2.log").read_text().splitlines():
        m = re.search(r"official (\S+): .*\[(\d+)/(\d+)\]", line)
        if m:
            off[m.group(1)] = 100 * int(m.group(2)) / int(m.group(3))
        m = re.search(r"stable (\S+): .*stable (\d+)/(\d+)", line)
        if m:
            stab[m.group(1)] = 100 * int(m.group(2)) / int(m.group(3))
    return off, stab


OFF, STAB = lane_results()
# Earlier runs (実験紀錄.md sections 5-7), seed 42, 100 episodes each.
OFF.update({"final_060000": 98, "final_120000": 94, "final60k": 98, "final60k_h50": 94,
            "rel80k": 95, "rel80k_h50": 98})
STAB.update({"final60k": 36, "final60k_h50": 67, "rel80k": 57, "rel80k_h50": 49})
OFF["rel2_080000"] = OFF.get("rel2_80k_s42")
# Mean and SD over the evaluation seeds (report/seed_stats.py), used by the bar charts when present.
SEED = json.load(open("report/seed_stats.json")) if Path("report/seed_stats.json").exists() else {}



def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)
    print(OUT / name)


def step_curve():
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=200)
    for key, steps, color, label in [("final", [20, 40, 60, 80, 100, 120], BLUE, T["final"]),
                                     ("rel2", [20, 40, 60, 80], ORANGE, T["rel2"])]:
        xs = [s for s in steps if OFF.get(f"{key}_{s:03d}000") is not None]
        ys = [OFF[f"{key}_{s:03d}000"] for s in xs]
        ax.plot(xs, ys, color=color, lw=2, marker="o", ms=5,
                markeredgecolor="white", markeredgewidth=1.5, label=label)
        ax.annotate(f"{ys[-1]:.0f}%", (xs[-1], ys[-1]), textcoords="offset points",
                    xytext=(9, 3 if key == "rel2" else -3), fontsize=8, color=INK)
    if LANG == "zh":
        for x, y, c, t, xyt in [(60, OFF.get("final_060000"), BLUE, "選用 6 萬步", (60, 78)), (80, OFF.get("rel2_080000"), ORANGE, "選用 8 萬步", (80, 62))]:
            if y is not None:
                ax.scatter([x], [y], s=150, facecolor="none", edgecolor=c, lw=1.4, zorder=4)
                ax.annotate(t, (x, y), xytext=xyt, ha="center", fontsize=8, color=c,
                            arrowprops=dict(arrowstyle="-", color=c, lw=0.8, shrinkB=7))
    ax.set_ylim(0, 108)
    ax.set_xlabel("訓練步數（萬步）" if LANG == "zh" else "training step (k)", color=INK2, fontsize=9)
    ax.set_ylabel(T["official"] + "（%）", color=INK2, fontsize=9)
    ax.set_xticks([20, 40, 60, 80, 100, 120])
    ax.set_xticklabels(["2", "4", "6", "8", "10", "12"] if LANG == "zh" else ["20", "40", "60", "80", "100", "120"])
    ax.set_xlim(14, 128)
    ax.set_title(T["steps_title"], color=INK, fontsize=10, loc="left")
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    save(fig, "exp_step_curve.png")


def paired_bars(names, labels, title, fname, highlight=None, width=6.4):
    fig, ax = plt.subplots(figsize=(width, 3.4), dpi=200)
    w = 0.36
    for i, n in enumerate(names):
        key = n if n in SEED else None
        for dx, test, color in [(-w / 2 - 0.01, "official", BLUE), (w / 2 + 0.01, "stable", ORANGE)]:
            sd = None
            if key and SEED[key][test]["n"] > 1:
                val, sd = SEED[key][test]["mean"], SEED[key][test]["sd"]
            else:
                val = (OFF if test == "official" else STAB).get(n)
            if val is None:
                ax.text(i + dx, 2, T["pending"], ha="center", va="bottom", fontsize=7, color=INK2, rotation=90)
                continue
            ax.bar(i + dx, val, w, color=color, edgecolor="white", linewidth=1)
            if sd is not None:
                ax.errorbar(i + dx, val, yerr=sd, color=INK, lw=1, capsize=3)
            ax.text(i + dx, val + (sd or 0) + 1.5, f"{val:.1f}" if sd is None else f"{val:.1f}\n±{sd:.1f}",
                    ha="center", va="bottom", fontsize=6.8, color=INK, linespacing=1.1)
    ax.set_xticks(range(len(names)), labels, fontsize=8)
    if highlight is not None:
        ax.get_xticklabels()[highlight].set_fontweight("bold")
    ax.set_ylim(0, 128); ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel(T["rate"], color=INK2, fontsize=9)
    ax.set_title(title, color=INK, fontsize=10, loc="left", linespacing=1.4)
    style(ax)
    ax.bar(0, 0, color=BLUE, label=T["official"])
    ax.bar(0, 0, color=ORANGE, label=T["stable"])
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    save(fig, fname)


def parse_loss(path):
    text = Path(path).read_text(errors="ignore").replace("\r", "\n")
    losses = [float(m.group(1)) for m in re.finditer(r"step:\S+.*?loss:([\d.]+)", text)]
    return [(i + 1) * LOG_FREQ for i in range(len(losses))], losses


ABL_NAME = {}  # code -> label in the legends (filled in --new mode)


def loss_curves(fname="exp_loss.png", main=None):
    fig = plt.figure(figsize=(9, 7), dpi=200)
    gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.12)
    a0 = fig.add_subplot(gs[0, :]); a1 = fig.add_subplot(gs[1, 0], sharey=a0); a2 = fig.add_subplot(gs[1, 1], sharey=a0)
    axes = [a0, a1, a2]
    for name, color, label in main or [("final", BLUE, T["final"] + ("（訓練至 12 萬步）" if LANG == "zh" else " (120k)")),
                                       ("act_cup_rel2", ORANGE, T["rel2"])]:
        s_, l = parse_loss(f"logs/train_{name}.log")
        axes[0].plot(s_, l, color=color, lw=1.4, label=f"{label}（{l[-1]:.3f}）")
    colors = {"NN": BLUE, "NW": ORANGE, "WN": AQUA, "WW": YELLOW}
    for k, c in colors.items():
        s_, l = parse_loss(f"logs/train_act_abl_{k}.log")
        axes[1].plot(s_, l, color=c, lw=1.4, label=f"{ABL_NAME.get(k, k)}（{l[-1]:.3f}）")
    for k in ("WN", "WW"):
        for aug in ("", "_aug"):
            s_, l = parse_loss(f"logs/train_act_abl_{k}{aug}.log")
            axes[2].plot(s_, l, color=colors[k], lw=1.4, ls="--" if aug else "-",
                         label=f"{ABL_NAME.get(k, k)}{'＋影像增強' if aug else ''}（{l[-1]:.3f}）")
    for ax, sub in zip(axes, (T["loss_main"], T["loss_abl"], T["loss_aug"])):
        ax.set_yscale("log")
        ax.set_xlabel("訓練步數（萬步）" if LANG == "zh" else "training step (k)", color=INK2, fontsize=9)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/10000:g}" if LANG == "zh" else f"{v/1000:.0f}"))
        ax.set_title(sub, color=INK, fontsize=9.5, loc="left")
        style(ax)
        ax.grid(True, axis="x", color=GRID, lw=0.6)
        ax.legend(frameon=False, fontsize=9, loc="upper right")
    for ax in axes[:2]:
        ax.set_ylabel(T["loss"], color=INK2, fontsize=9)
    fig.suptitle(T["loss_title"] + ("；括號內為最後一次記錄的損失（最後 200 步的平均）" if LANG == "zh" else ""), color=INK, fontsize=10, x=0.01, ha="left")
    save(fig, fname)


def loss_e123():
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=200)
    for name, color, label in [("v1", BLUE, "E1 基準模型"), ("v2", ORANGE, "E2 分布補強模型"), ("v3", AQUA, "E3 等量對照模型")]:
        s_, l = parse_loss(f"logs/train_{name}.log")
        ax.plot(s_, l, color=color, lw=1.4, label=f"{label}（{l[-1]:.3f}）")
    ax.set_yscale("log")
    ax.set_xlabel("訓練步數（萬步）", color=INK2, fontsize=9)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/10000:g}"))
    ax.set_ylabel("訓練損失", color=INK2, fontsize=9)
    ax.set_title("E1～E3 的訓練損失（L1 + 10 × KL，對數座標）；括號內為最後一次記錄的損失", color=INK, fontsize=9.5, loc="left")
    style(ax); ax.grid(True, axis="x", color=GRID, lw=0.6)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    save(fig, "loss_v1_v2_v3.png")


if __name__ == "__main__" and NEW:
    ABL_NAME.update(NN="位置窄、光照窄", NW="位置窄、光照寬", WN="位置寬、光照窄", WW="位置寬、光照寬")
    T.update(loss_main="(a) 實驗一的四個模型", loss_abl="(b) 實驗二的四個模型（關閉影像資料增強）",
             loss_aug="(c) 影像資料增強的比較（虛線為開啟）")
    paired_bars(["abl_NN", "abl_NW", "abl_WN", "abl_WW"], T["abl"],
                "實驗二：杯體位置與光照的取樣範圍\n各 250～251 筆、4 萬步；5 組評估種子，平均 ± 樣本標準差",
                "data_distribution_ablation.png")
    paired_bars(["final60k", "final60k_h50", "rel80k", "rel80k_h50", "rel2_80k", "rel2_80k_h50", "slow80k"],
                ["基本示範\n100 步", "基本示範\n50 步", "原地釋放\n100 步", "原地釋放\n50 步",
                 "杯體對準\n100 步", "杯體對準\n50 步", "緩降放置\n100 步\n（最終提交）"],
                "實驗一四個模型的兩項成功率（5 組評估種子，平均 ± 樣本標準差）", "new_official_vs_stable.png",
                highlight=6, width=7.4)
    loss_curves("fig08_act_training_loss.png", [("final", BLUE, "基本示範模型（訓練至 12 萬步）"),
                                 ("rel", AQUA, "原地釋放模型"),
                                 ("act_cup_rel2", ORANGE, "杯體對準模型"),
                                 ("slow", YELLOW, "緩降放置模型（最終提交）")])
elif __name__ == "__main__":
    step_curve()
    paired_bars(["abl_NN", "abl_NW", "abl_WN", "abl_WW"], T["abl"], T["abl_title"], "exp_ablation.png")
    paired_bars(["abl_WN", "abl_WN_aug", "abl_WW", "abl_WW_aug"], T["aug"], T["aug_title"], "exp_augmentation.png")
    OFF["rel2_80k_h50"], STAB["rel2_80k_h50"] = OFF.get("rel2_80k_h50_s42"), STAB.get("rel2_80k_h50_s42")
    OFF["rel2_80k"], STAB["rel2_80k"] = OFF.get("rel2_80k_s42"), STAB.get("rel2_80k_s42")
    paired_bars(["final60k", "final60k_h50", "rel80k", "rel80k_h50", "rel2_80k", "rel2_80k_h50"],
                T["cmp"], T["cmp_title"], "exp_official_vs_stable.png", highlight=4)
    loss_curves()
    if LANG == "zh":
        loss_e123()
