"""圖 6-1：最終提交模型的兩個評估回合（一個維持堆疊、一個在符合條件後傾倒），依事件時間選取影格並裁切杯體區域。

用法：.venv/bin/python report/make_filmstrip_stable.py [run_dir] [cam]
預設：report/rollout_frames/stable_rel2_80k_s42（最終提交模型，14 秒、不提前終止；影格與 rel.txt 每 15 步一筆）。
輸出：report/figures/zh/rollout_stable_vs_topple_<cam>.png
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image

root = Path(sys.argv[1] if len(sys.argv) > 1 else "report/rollout_frames/stable_rel2_80k_s42")
cam = sys.argv[2] if len(sys.argv) > 2 else "front"
for fam in ("Noto Sans CJK TC", "Noto Sans Mono CJK TC"):
    if any(f.name == fam for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = fam
        break
INK, INK2 = "#191919", "#666666"
BLUE = "#257de0"
CROP = (150, 130, 390, 310)  # 640x480 正面影像中杯體與夾爪所在區域（4:3）


def rows_of(ep):
    return [list(map(float, l.split())) for l in (ep / "rel.txt").read_text().splitlines() if l.strip()]


def good(r):
    return (r[1] ** 2 + r[2] ** 2) ** 0.5 <= 0.02 and 0.08 <= r[3] <= 0.10


def events(ep, stable):
    R = rows_of(ep)
    first = next(i for i, r in enumerate(R) if good(r))
    carry = next(i for i, r in enumerate(R) if r[3] > 0.12 and (r[1] ** 2 + r[2] ** 2) ** 0.5 < 0.10)
    ev = [(carry, "搬運中"), (first, "首次記錄到符合條件")]
    if stable:
        ev.append((first + 6, "首次符合後 1.5 秒"))
    else:
        drop = next(i for i in range(first + 1, len(R)) if not good(R[i]))
        ev.append((drop, "首次不再符合（傾倒）"))
    ev.append((len(R) - 1, "最後一筆紀錄"))
    return R, ev


eps = sorted(root.glob("ep*"))
stable = next(e for e in eps if good(rows_of(e)[-1]))
topple = next(e for e in eps if any(good(r) for r in rows_of(e)) and not good(rows_of(e)[-1]))
names = [f"(a) 第 14 秒仍維持堆疊（{stable.name}）", f"(b) 曾符合條件，之後傾倒（{topple.name}）"]

fig, axes = plt.subplots(2, 4, figsize=(10.4, 5.4), dpi=200)
for r, (ep, is_stable) in enumerate(((stable, True), (topple, False))):
    R, ev = events(ep, is_stable)
    for c, (i, tag) in enumerate(ev):
        step, dx, dy, dz = R[i]
        ax = axes[r, c]
        ax.imshow(Image.open(ep / f"{cam}_{int(step):04d}.png").crop(CROP))
        ax.set_xticks([]); ax.set_yticks([])
        ok = good(R[i])
        for sp in ax.spines.values():
            sp.set_color(BLUE if ok else "#c0c6cc"); sp.set_linewidth(2.4 if ok else 0.8)
        ax.set_title(f"t = {step / 60:.2f} 秒｜{tag}", fontsize=9.5, color=INK, loc="left")
        ax.set_xlabel(f"水平距離 {100 * (dx ** 2 + dy ** 2) ** 0.5:.1f} cm，高度差 {100 * dz:.1f} cm",
                      fontsize=9.5, color=BLUE if ok else INK2)
    axes[r, 0].text(0, 1.2, names[r], transform=axes[r, 0].transAxes, fontsize=10.5, color=INK, weight="bold")
fig.text(0.01, 0.0, "藍色外框 = 該時刻符合本研究的堆疊判定條件（水平距離 ≤ 2 cm、高度差 8～10 cm）。影像與位置每 15 個控制步（0.25 秒）記錄一次；"
         "最後一筆紀錄為 13.75 秒，即第 14 秒堆疊成功率判定所用的紀錄。", fontsize=8.5, color=INK2)
fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.1, wspace=0.06, hspace=0.62)
out = Path("report/figures/zh") / f"rollout_stable_vs_topple_{cam}.png"
fig.savefig(out, facecolor="white", bbox_inches="tight")
print(out, stable.name, topple.name)
