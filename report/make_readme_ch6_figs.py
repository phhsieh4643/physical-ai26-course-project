"""Chapter-6 (advanced task: instructed cup stacking) figures for README_zh.md.

Usage (from the repo root): PYTHONPATH=report .venv/bin/python report/make_readme_ch6_figs.py
(run report/advanced_stats.py first: it writes report/advanced_stats.json)
Writes report/figures/zh/ (ch6_*.png, plus fig11/fig12, the names shared with report/report_zh.md):
  ch6_overview.png      how each advanced dataset follows from the previous model (figure 6-2)
  fig11_instruction_rollouts.png  front-camera frames: SmolVLA baseline model (S0) doing both directions, ACT stacking the wrong way (seed 42)
  ch6_distribution.png  initial cup positions and lighting of the advanced datasets (Chapter-2 style)
  ch6_coverage.png      coverage heat maps of the same datasets (Chapter-2 style)
  ch6_distance.png      start distance between the cups per instruction direction: training data vs evaluation
  ch6_direction.png     official-style success per instruction direction (seeds 42 + 7)
  ch6_loss.png          SmolVLA training loss (S5 and S6 continue from the recovery-demo model S4 at 30k steps)
  ch6_grasp.png         baseline model (S0): hand-cup offset at the first gripper close vs whether the cup was lifted (20 episodes)
  ch6_modes.png         14 s stacking eval outcome of ACT, baseline (S0), S4, S5, S6 (seed 42, 100 episodes, per direction)
  fig12_instruction_training_steps.png  training steps and action-execution steps (seed 42)
  ch6_dist_success.png  S4 vs S5 vs S6: success per direction and start-distance bin (seeds 42 + 7)
Results are read from the rollout logs (logs/rollout_instruct_<name>_s<seed>.log -> jsonl), the watch captures
in report/rollout_frames/instruct/ and report/data/s0_grasp_offsets.tsv.
"""
import json
import re
import sys
from pathlib import Path

sys.argv = sys.argv[:1]          # make_exp_figs (imported by make_review_figs) reads argv
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np               # noqa: E402
from PIL import Image            # noqa: E402

import make_readme_figs as rf    # noqa: E402
import make_review_figs as vf    # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, INK, INK2, GRID = vf.BLUE, vf.ORANGE, vf.AQUA, vf.YELLOW, vf.INK, vf.INK2, vf.GRID
GRAY, DARK = "#b9b9b9", "#4a4a4a"
DIRS = [("blue_on_pink", "藍疊粉", BLUE), ("pink_on_blue", "粉疊藍", ORANGE)]
MODELS = [("act", "ACT 對照模型\n（不讀指令）"), ("smol", "SmolVLA\n基準模型"), ("S4_30k", "SmolVLA\n修正示範模型"), ("S5_10k", "SmolVLA\n長距離補充模型"),
          ("S6_20k", "SmolVLA\n搬運修正模型")]
WATCH = {"act": ("act_s42", "watch_instruct_act_s42"), "smol": ("smol_s42", "watch_instruct_smol_s42"),
         "S4": ("S4_30k_watch_s42", "watch_instruct_S4_30k_watch_s42"),
         "S5": ("S5_10k_watch_s42", "watch_instruct_S5_10k_watch_s42"),
         "S6": ("S6_20k_watch_s42", "watch_instruct_S6_20k_watch_s42")}
ADV = [("指令\n資料集", "cup_instruct"), ("指令修正\n資料集", "cup_instruct_dart"), ("長距離補充\n資料集", "cup_instruct_s5"),
       ("搬運修正\n資料集", "cup_instruct_s6")]
CAP = Path("report/rollout_frames/instruct")


def jsonl_of(log):
    return re.findall(r"outputs/rollout/[0-9-]+\.jsonl", Path(log).read_text(errors="ignore"))[-1]


def episodes(path):
    return [r for r in (json.loads(l) for l in open(path) if l.strip()) if r.get("type") == "episode"]


def direction(instruction):
    t = instruction.lower()
    return "blue_on_pink" if t.index("blue") < t.index("pink") else "pink_on_blue"


def distance(e):
    b, p = e["factors"]["object_position"]["blue_cup"], e["factors"]["object_position"]["pink_cup"]
    return 100 * ((b[0] - p[0]) ** 2 + (b[1] - p[1]) ** 2) ** 0.5


def official(name, seeds=(42, 7)):
    out = []
    for s in seeds:
        out += episodes(jsonl_of(f"logs/rollout_instruct_{name}_s{s}.log"))
    return out


# ---------------------------------------------------------------- screenshots
def rollout():
    rows = [("smol_s42", 10, "SmolVLA 基準模型｜指令：pick up the blue cup and place it on the pink cup.（藍疊粉）→ 成功"),
            ("smol_s42", 1, "SmolVLA 基準模型｜指令：pick up the pink cup and place it on the blue cup.（粉疊藍）→ 成功"),
            ("act_s42", 48, "ACT 對照模型｜指令：pick up the pink object and place it on the blue object.（粉疊藍）→ 疊錯方向")]
    steps = [(0, "開始（0 秒）"), (270, "夾取（4.5 秒）"), (405, "搬運（6.75 秒）"), (825, "結束（13.75 秒）")]
    fig, axes = plt.subplots(len(rows), len(steps), figsize=(12, 6.9), dpi=170)
    for r, (run, ep, title) in enumerate(rows):
        for c, (st, lab) in enumerate(steps):
            im = Image.open(CAP / run / f"ep{ep:03d}" / f"front_{st:04d}.png").crop((175, 120, 495, 340))
            ax = axes[r, c]
            ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(GRID)
            if r == len(rows) - 1:
                ax.set_xlabel(lab, fontsize=10, color=INK, labelpad=6)
        axes[r, 0].annotate(title, (0, 1.05), xycoords="axes fraction", fontsize=9.5, color=INK, weight="bold")
    fig.text(0.01, 0.005, "正面相機畫面（裁切放大），種子 42 的第 14 秒堆疊評估。第 1、2 列為 SmolVLA 基準模型的第 10、1 回合；第 3 列為 ACT 的第 48 回合。",
             fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1), h_pad=3.0)
    fig.savefig(rf.OUT / "fig11_instruction_rollouts.png", facecolor="white")
    plt.close(fig)
    print("saved fig11_instruction_rollouts.png")


# ---------------------------------------------------------------- data
def distribution():
    data = {n: rf.load(n) for _, n in ADV}
    rf.fig_distribution(data, ADV, "ch6_distribution.png")
    rf.fig_coverage_heatmaps(data, ADV, "ch6_coverage.png")


def distance_fig():
    st = json.load(open("report/advanced_stats.json"))
    ev = official("S4_30k")
    bins = np.arange(10, 47, 2)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.3), dpi=200, sharey=True)
    for ax, (d, lab, col) in zip(axes, DIRS):
        for name, label, style in [("cup_instruct_dart", "指令修正資料集（修正示範模型的訓練資料）", "-"),
                                   ("cup_instruct_s5", "長距離補充資料集", "--"),
                                   ("cup_instruct_s6", "搬運修正資料集", "-.")]:
            x = np.array(st[name]["distance"][d])
            ax.hist(x, bins=bins, density=True, histtype="step", lw=1.6, ls=style, color=col, label=f"{label}，{len(x)} 筆")
        x = np.array([distance(e) for e in ev if direction(e["instruction"]) == d])
        ax.hist(x, bins=bins, density=True, histtype="stepfilled", color=GRAY, alpha=0.55, lw=0,
                label=f"評估回合（種子 42、7），{len(x)} 回合")
        ax.axvline(25, color=INK2, lw=0.8, ls=":", zorder=0)
        ax.set_ylim(0, 0.115)
        ax.set_title(f"({'ab'[DIRS.index((d, lab, col))]}) {lab}", fontsize=9.5, color=INK, loc="left")
        ax.set_xlabel("兩杯起始距離（cm）", fontsize=8.5, color=INK2)
        ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=1, fontsize=7, loc="upper left")
        ax.set_xlim(10, 42)
        vf.style(ax)
    axes[0].set_ylabel("比例密度", fontsize=8.5, color=INK2)
    vf.save(fig, "ch6_distance.png")


# ---------------------------------------------------------------- results
def direction_fig():
    fig, ax = plt.subplots(figsize=(7.6, 3.3), dpi=200)
    w = 0.36
    for i, (key, _) in enumerate(MODELS):
        eps = official(key)
        for j, (d, label, color) in enumerate(DIRS):
            sel = [e for e in eps if direction(e["instruction"]) == d]
            v = 100 * sum(e["status"] == "succeeded" for e in sel) / len(sel)
            x = i + (j - 0.5) * (w + 0.03)
            ax.bar(x, v, w, color=color, label=label if i == 0 else None, zorder=2)
            ax.annotate(f"{v:.0f}%", (x, v), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels([m[1] for m in MODELS], fontsize=8, linespacing=1.4)
    ax.set_ylim(0, 108)
    ax.set_ylabel("官方式任務成功率（%）", fontsize=8.5, color=INK2)
    ax.set_title("各指令方向的成功率（種子 42、7 合計，各 200 回合）", fontsize=9.5, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    vf.style(ax)
    vf.save(fig, "ch6_direction.png")


def parse_loss(path, offset=0):
    text = Path(path).read_text(errors="ignore").replace("\r", "\n")
    losses = [float(m.group(1)) for m in re.finditer(r"step:\S+.*?loss:([\d.]+)", text)]
    return [offset + 200 * (i + 1) for i in range(len(losses))], losses  # --log_freq=200


def loss():
    fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=200)
    for f, label, color, off in [("train_smolvla_instruct", "基準模型：指令資料集", BLUE, 0),
                                 ("train_smolvla_S1_aug", "基準模型＋影像資料增強：指令資料集", YELLOW, 0),
                                 ("train_smolvla_S4_dart", "修正示範模型：指令修正資料集", ORANGE, 0),
                                 ("train_smolvla_S5", "長距離補充模型：自修正示範模型 3 萬步接續（長距離補充資料集）", AQUA, 30000),
                                 ("train_smolvla_S6", "搬運修正模型：自修正示範模型 3 萬步接續（搬運修正資料集）", DARK, 30000)]:
        s, l = parse_loss(f"logs/{f}.log", off)
        ax.plot(s, l, color=color, lw=1.6, label=label, solid_capstyle="round")
    ax.set_yscale("log")
    ax.set_xlabel("訓練步數", fontsize=8.5, color=INK2)
    ax.set_ylabel("訓練損失（對數刻度）", fontsize=8.5, color=INK2)
    ax.set_title("SmolVLA 的訓練損失（flow matching 損失）", fontsize=9.5, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=7.5)
    vf.style(ax, grid="both")
    vf.save(fig, "ch6_loss.png")


def grasp():
    rows = [l.split("\t") for l in Path("report/data/s0_grasp_offsets.tsv").read_text().splitlines()[1:]]
    xy = np.array([float(r[6]) for r in rows])
    lifted = np.array([r[7] != "沒拿起" for r in rows])
    fig, ax = plt.subplots(figsize=(6.6, 2.4), dpi=200)
    rng = np.random.default_rng(0)
    for ok, y, col, lab in [(True, 1, AQUA, "夾起"), (False, 0, ORANGE, "未夾起")]:
        x = xy[lifted == ok]
        ax.scatter(x, y + rng.uniform(-0.12, 0.12, len(x)), s=36, color=col, edgecolor="white", lw=0.8, zorder=3,
                   label=f"{lab}（{len(x)} 回合）")
    ax.axvspan(13, 15, color=GRID, zorder=1)
    ax.annotate("13～15 mm", (14, 1.38), ha="center", fontsize=8, color=INK2)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["未夾起", "夾起"], fontsize=8.5)
    ax.set_ylim(-0.5, 1.6); ax.set_xlim(0, 72)
    ax.set_xlabel("夾爪第一次關閉時，手與杯體中心的水平偏差（mm）", fontsize=8.5, color=INK2)
    ax.set_title("SmolVLA 基準模型的夾取偏差（種子 42 的 20 個回合）", fontsize=9.5, color=INK, loc="left")
    vf.style(ax, grid="x")
    vf.save(fig, "ch6_grasp.png")


MODES = [("correct", "第 14 秒仍維持堆疊", AQUA), ("stacked_then_lost", "曾符合條件，第 14 秒未維持", YELLOW),
         ("lifted_near_miss(<4cm)", "夾起並接近（< 4 cm），但未疊上", BLUE), ("lifted_far", "夾起但未接近（≥ 4 cm）", ORANGE),
         ("never_lifted", "未夾起", GRAY), ("wrong_dir", "曾疊錯方向", DARK)]


def watch_modes(cap, log):
    """Same classification as report/advanced_watch_modes.py -> {direction: {mode: count}}."""
    out = {d: {m: 0 for m, _, _ in MODES} for d, _, _ in DIRS}
    for e in episodes(log):
        d = direction(e["instruction"]); s = 1 if d == "blue_on_pink" else -1
        rows = [list(map(float, l.split())) for l in (cap / f"ep{e['episode']:03d}" / "rel.txt").read_text().splitlines() if l.strip()]
        def ok(r): return (r[1] ** 2 + r[2] ** 2) ** 0.5 <= 0.02 and 0.08 <= s * r[3] <= 0.10
        if ok(rows[-1]): m = "correct"
        elif any(ok(r) for r in rows): m = "stacked_then_lost"
        elif any(-s * r[3] >= 0.08 and (r[1] ** 2 + r[2] ** 2) ** 0.5 <= 0.02 for r in rows): m = "wrong_dir"
        elif any(s * r[3] > 0.03 for r in rows):
            near = [(r[1] ** 2 + r[2] ** 2) ** 0.5 for r in rows if s * r[3] > 0.06]
            m = "lifted_near_miss(<4cm)" if near and min(near) < 0.04 else "lifted_far"
        else: m = "never_lifted"
        out[d][m] += 1
    return out


def modes():
    res = {k: watch_modes(CAP / c, jsonl_of(f"logs/{l}.log")) for k, (c, l) in WATCH.items()}
    labels = [("act", "ACT 對照模型"), ("smol", "基準模型"), ("S4", "修正示範模型"), ("S5", "長距離補充模型"), ("S6", "搬運修正模型")]
    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=200)
    y = 0; ticks = []
    for key, name in labels:
        for d, dl, _ in DIRS:
            left = 0; n = sum(res[key][d].values())
            for m, _, col in MODES:
                v = res[key][d][m]
                if v:
                    ax.barh(y, 100 * v / n, left=left, color=col, height=0.7, edgecolor="white", lw=1)
                    if 100 * v / n >= 7:
                        ax.text(left + 50 * v / n, y, str(v), ha="center", va="center", fontsize=7.5,
                                color="white" if col in (DARK, BLUE, ORANGE) else INK)
                    left += 100 * v / n
            ticks.append((y, f"{name}｜{dl}（{n}）"))
            y += 1
        y += 0.4
    ax.set_yticks([t[0] for t in ticks]); ax.set_yticklabels([t[1] for t in ticks], fontsize=8)
    ax.invert_yaxis(); ax.set_xlim(0, 100)
    ax.set_xlabel("回合比例（%）；色塊內數字為回合數", fontsize=8.5, color=INK2)
    ax.set_title("第 14 秒堆疊評估的結果分類（種子 42，各 100 回合）", fontsize=9.5, color=INK, loc="left")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in MODES]
    ax.legend(handles, [l for _, l, _ in MODES], frameon=False, fontsize=7.2, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, -0.16))
    vf.style(ax, grid="x")
    vf.save(fig, "ch6_modes.png")


def steps():
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.0), dpi=200, gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    for xs, ys, col, lab in [([1, 2, 3], [10, 30, 25], BLUE, "基準模型（指令資料集）"), ([2, 3], [85, 84], ORANGE, "修正示範模型（指令修正資料集）")]:
        ax.plot(xs, ys, color=col, lw=2, marker="o", ms=6, mec="white", mew=1.2, label=lab)
        for x, v in zip(xs, ys):
            ax.annotate(f"{v}%", (x, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color=INK)
    ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["1 萬", "2 萬", "3 萬"], fontsize=8.5)
    ax.set_xlim(0.6, 3.4); ax.set_ylim(0, 100)
    ax.set_xlabel("訓練步數", fontsize=8.5, color=INK2); ax.set_ylabel("官方式任務成功率（%）", fontsize=8.5, color=INK2)
    ax.set_title("(a) 訓練步數", fontsize=9.5, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=7.5, loc="center right")
    vf.style(ax)
    ax = axes[1]
    for i, (lab, v) in enumerate([("50 步（預設）", 25), ("25 步", 22), ("10 步", 13)]):
        ax.bar(i, v, 0.6, color=BLUE, zorder=2)
        ax.annotate(f"{v}%", (i, v), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8, color=INK)
    ax.set_xticks(range(3)); ax.set_xticklabels(["50 步\n（預設）", "25 步", "10 步"], fontsize=8, linespacing=1.3)
    ax.set_ylim(0, 100)
    ax.set_title("(b) 基準模型的動作執行步數", fontsize=9.5, color=INK, loc="left")
    vf.style(ax)
    vf.save(fig, "fig12_instruction_training_steps.png")


def dist_success():
    edges = [11, 17, 21, 25, 45]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.4), dpi=200, sharey=True)
    for ax, (d, dl, _) in zip(axes, DIRS):
        for j, (name, lab, col) in enumerate([("S4_30k", "修正示範模型", BLUE), ("S5_10k", "長距離補充模型", ORANGE),
                                              ("S6_20k", "搬運修正模型", AQUA)]):
            eps = [e for e in official(name) if direction(e["instruction"]) == d]
            for b in range(len(edges) - 1):
                sel = [e for e in eps if edges[b] <= distance(e) < edges[b + 1]]
                v = 100 * sum(e["status"] == "succeeded" for e in sel) / len(sel)
                x = b + (j - 1) * 0.28
                ax.bar(x, v, 0.26, color=col, label=lab if b == 0 else None, zorder=2)
                ax.annotate(f"{sum(e['status'] == 'succeeded' for e in sel)}/{len(sel)}", (x, v), textcoords="offset points",
                            xytext=(0, 3), ha="center", fontsize=5.6, color=INK)
        ax.set_xticks(range(len(edges) - 1))
        ax.set_xticklabels([f"{edges[i]}～{edges[i + 1]}" if i < len(edges) - 2 else f"≥ {edges[i]}" for i in range(len(edges) - 1)], fontsize=8)
        ax.set_xlabel("兩杯起始距離（cm）", fontsize=8.5, color=INK2)
        ax.set_ylim(0, 118)
        ax.set_title(f"({'ab'[[x[0] for x in DIRS].index(d)]}) {dl}", fontsize=9.5, color=INK, loc="left")
        if d == "pink_on_blue":
            ax.legend(frameon=False, fontsize=7.5, loc="upper right", ncol=3, bbox_to_anchor=(1, 1.13))
        vf.style(ax)
    axes[0].set_ylabel("官方式任務成功率（%）", fontsize=8.5, color=INK2)
    vf.save(fig, "ch6_dist_success.png")


def overview():
    """Figure 6-2: how each advanced dataset follows from the previous model's failure, and the model trained on it."""
    from make_readme_ch2_figs import arrow as c2arrow, box as c2box
    blue = rf.BLUE_CUP
    fig, ax = plt.subplots(figsize=(13.2, 8.4), dpi=170)
    ax.set_xlim(0, 13.2); ax.set_ylim(0, 8.4); ax.axis("off")
    ax.text(0.4, 8.15, "資料集", fontsize=13, weight="bold", color=INK)
    ax.text(7.6, 8.15, "以此資料集訓練的模型（成功率為種子 42／7）", fontsize=13, weight="bold", color=INK)
    xl, wl, xr, wr, h = 0.4, 5.6, 7.6, 5.3, 1.05
    ys = [6.75, 4.75, 2.75, 0.75]
    data = [(["指令資料集（cup_instruct）", "672 筆｜依指令決定方向的示範（理想路徑）"], {}),
            (["指令修正資料集（cup_instruct_dart）", "1,136 筆｜＋464 筆修正示範（夾取前擾動）"], {"edge": blue, "lw": 2.0}),
            (["長距離補充資料集（cup_instruct_s5）", "1,286 筆｜刪除 38 筆錯誤示範＋188 筆長距離粉疊藍修正示範"], {}),
            (["搬運修正資料集（cup_instruct_s6）", "1,461 筆｜＋175 筆長距離粉疊藍修正示範（含搬運階段修正）"], {})]
    models = [(["SmolVLA 基準模型（S0）", "官方式 25%／25%｜第 14 秒堆疊 16%／18%",
                "同資料集：＋影像增強（S1）約 11%；ACT 對照模型 3%／6%"], {}),
              (["SmolVLA 修正示範模型（S4）｜最終模型", "官方式 84%／89%｜第 14 秒堆疊 60%／61%"], {"edge": blue, "lw": 2.0}),
              (["SmolVLA 長距離補充模型（S5）", "官方式 84%／89%｜第 14 秒堆疊 68%／—"], {}),
              (["SmolVLA 搬運修正模型（S6）", "官方式 84%／90%｜第 14 秒堆疊 63%／63%"], {})]
    train = ["自預訓練權重", "自預訓練權重", "自 S4 的權重", "自 S4 的權重"]
    for y, (dl, dk), (ml, mk), t in zip(ys, data, models, train):
        c2box(ax, xl, y, wl, h, dl, **dk)
        c2box(ax, xr, y, wr, h, ml, **mk)
        c2arrow(ax, xl + wl, y + h / 2, xr, y + h / 2)
        ax.text((xl + wl + xr) / 2, y + h / 2 + 0.14, t, ha="center", fontsize=9, color=INK2)
    labels = ["基準模型夾取時手偏離杯子 2～5 cm 而夾空\n→ 加入「偏離後修正」的示範",
              "失敗集中在長距離的粉疊藍；38 筆示範未照指令疊好\n→ 刪除錯誤示範、補充長距離粉疊藍示範",
              "成功率不變，仍有「搬運過短」\n→ 加入搬運階段的修正示範"]
    for i, lab in enumerate(labels):
        c2arrow(ax, xl + wl / 2, ys[i], xl + wl / 2, ys[i + 1] + h, lab)
    fig.savefig(rf.OUT / "ch6_overview.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    overview()
    rollout()
    distribution()
    distance_fig()
    direction_fig()
    loss()
    grasp()
    modes()
    steps()
    dist_success()
