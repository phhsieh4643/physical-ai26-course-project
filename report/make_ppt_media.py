"""Presentation videos: front | wrist camera side by side with an English caption bar (30 fps H.264).

usage:
  .venv/bin/python report/make_ppt_media.py demo <dataset dir> <episode> <out.mp4> [title]
      one recorded demonstration, cut from the dataset's AV1 videos (60 fps, every 2nd frame kept)
  .venv/bin/python report/make_ppt_media.py rollout <episode frame dir> <out.mp4> <title> [instruction]
      frames saved by report/stable_test/rollout_watch.py with CAPTURE_EVERY=2 (front_XXXX.png, wrist_XXXX.png)
  .venv/bin/python report/make_ppt_media.py grid <dataset dir> <out.mp4> <title> <ep> <ep> <ep> <ep>
      front camera of four demonstrations in a 2 x 2 grid (shows the randomized cup positions and lighting)
"""
import glob
import sys
from pathlib import Path

import av
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"
BOLD = "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"
FPS = 30
BAR = 76


def episode_info(root, ep):
    df = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(f"{root}/meta/episodes/chunk-*/*.parquet")))
    return df[df["episode_index"] == ep].iloc[0]


def read_clip(root, row, cam, step=2):
    """Frames of one episode from the dataset video of one camera, every `step`-th frame."""
    key = f"observation.images.{cam}"
    path = f"{root}/videos/{key}/chunk-{row[f'videos/{key}/chunk_index']:03d}/file-{row[f'videos/{key}/file_index']:03d}.mp4"
    t0, t1 = row[f"videos/{key}/from_timestamp"], row[f"videos/{key}/to_timestamp"]
    frames = []
    with av.open(path) as c:
        s = c.streams.video[0]
        c.seek(int(max(t0 - 1.0, 0) / s.time_base), stream=s, backward=True)
        for f in c.decode(s):
            t = float(f.pts * s.time_base)
            if t < t0 - 1e-3:
                continue
            if t >= t1 - 1e-3:
                break
            frames.append(f.to_ndarray(format="rgb24"))
    return frames[::step]


def caption(img, title, sub=None, clock=None):
    """Caption bar on top (title, optional second line) and a clock in the lower right corner."""
    w, h = img.size
    out = Image.new("RGB", (w, h + BAR), "#111418")
    out.paste(img, (0, BAR))
    d = ImageDraw.Draw(out)

    def fit(text, path, size):  # shrink the font until the text fits the bar
        while size > 12 and d.textlength(text, font=ImageFont.truetype(path, size)) > w - 32:
            size -= 1
        return ImageFont.truetype(path, size)

    if sub:
        d.text((16, 8), title, font=fit(title, BOLD, 26), fill="white")
        d.text((16, 42), sub, font=fit(sub, FONT, 24), fill="#d0d7de")
    else:
        d.text((16, BAR // 2), title, font=fit(title, BOLD, 28), fill="white", anchor="lm")
    if clock is not None:
        f = ImageFont.truetype(BOLD, 26)
        txt = f"t = {clock:5.2f} s"
        x1, y1 = w - 14, h + BAR - 12
        bb = d.textbbox((x1, y1), txt, font=f, anchor="rb")
        d.rectangle((bb[0] - 8, bb[1] - 6, bb[2] + 8, bb[3] + 6), fill=(0, 0, 0))
        d.text((x1, y1), txt, font=f, fill="white", anchor="rb")
    return out


def label(img, text):
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(BOLD, 20)
    bb = d.textbbox((10, 8), text, font=f)
    d.rectangle((bb[0] - 6, bb[1] - 4, bb[2] + 6, bb[3] + 4), fill=(0, 0, 0))
    d.text((10, 8), text, font=f, fill="white")
    return img


def write(frames, out):
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    w, h = frames[0].size
    with av.open(out, "w") as c:
        s = c.add_stream("libx264", rate=FPS)
        s.width, s.height, s.pix_fmt = w - w % 2, h - h % 2, "yuv420p"
        s.options = {"crf": "18", "preset": "slow", "movflags": "+faststart"}
        for im in frames:
            for p in s.encode(av.VideoFrame.from_ndarray(np.asarray(im)[: s.height, : s.width], format="rgb24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)
    print("saved", out, f"{len(frames) / FPS:.1f} s")


def side_by_side(front, wrist):
    a = label(Image.fromarray(front), "Front camera")
    b = label(Image.fromarray(wrist), "Wrist camera")
    out = Image.new("RGB", (a.width + b.width + 6, a.height), "#111418")
    out.paste(a, (0, 0)); out.paste(b, (a.width + 6, 0))
    return out


def demo(root, ep, out, title=None):
    row = episode_info(root, ep)
    task = list(row["tasks"])[0]
    front, wrist = read_clip(root, row, "front"), read_clip(root, row, "wrist")
    n = min(len(front), len(wrist))
    title = title or f"Expert demonstration (state machine) | {Path(root).name} episode {ep}"
    write([caption(side_by_side(front[i], wrist[i]), title, f'Instruction: "{task}"', i / FPS) for i in range(n)], out)


def rollout(d, out, title, instruction=None):
    fr = sorted(glob.glob(f"{d}/front_*.png"))
    wr = {Path(p).name.split("_")[1]: p for p in glob.glob(f"{d}/wrist_*.png")}
    frames = []
    for p in fr:
        k = Path(p).name.split("_")[1]
        if k not in wr:
            continue
        step = int(k.split(".")[0])
        frames.append(caption(side_by_side(np.asarray(Image.open(p).convert("RGB")),
                                           np.asarray(Image.open(wr[k]).convert("RGB"))),
                              title, f'Instruction: "{instruction}"' if instruction else None, step / 60))
    write(frames, out)


def grid(root, out, title, eps):
    clips, tasks = [], []
    for ep in eps:
        row = episode_info(root, ep)
        clips.append(read_clip(root, row, "front"))
    n = min(len(c) for c in clips)
    frames = []
    for i in range(n):
        tiles = [label(Image.fromarray(c[i]).resize((480, 360), Image.LANCZOS), f"episode {ep}") for c, ep in zip(clips, eps)]
        g = Image.new("RGB", (960 + 6, 720 + 6), "#111418")
        for j, t in enumerate(tiles):
            g.paste(t, ((j % 2) * 486, (j // 2) * 366))
        frames.append(caption(g, title, None, i / FPS))
    write(frames, out)


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    if cmd == "demo":
        demo(a[0], int(a[1]), a[2], a[3] if len(a) > 3 else None)
    elif cmd == "rollout":
        rollout(a[0], a[1], a[2], a[3] if len(a) > 3 else None)
    elif cmd == "grid":
        grid(a[0], a[1], a[2], [int(x) for x in a[3:7]])
    else:
        sys.exit(__doc__)
