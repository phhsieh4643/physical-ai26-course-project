"""Presentation videos: front | wrist camera side by side with an English caption bar (30 fps H.264).

usage:
  .venv/bin/python report/make_ppt_media.py demo <dataset dir> <episode> <out.mp4> [title]
      one recorded demonstration, cut from the dataset's AV1 videos (60 fps, every 2nd frame kept)
  .venv/bin/python report/make_ppt_media.py rollout <episode frame dir> <out.mp4> <title> [instruction]
      frames saved by report/stable_test/rollout_watch.py with CAPTURE_EVERY=2 (front_XXXX.png, wrist_XXXX.png)
  .venv/bin/python report/make_ppt_media.py grid <dataset dir> <out.mp4> <title> <ep> <ep> <ep> <ep>
      front camera of four demonstrations in a 2 x 2 grid (shows the randomized cup positions and lighting)
  .venv/bin/python report/make_ppt_media.py compare <out.mp4> <title> <seconds | start-end> <speed> <dir:ep:label> [<dir:ep:label> ...]
      one row (front | wrist) per demonstration, first <seconds> (or the window start-end) of each, played at <speed> (0.5 = half speed);
      a demonstration shorter than the others holds its last frame; <dir> may also be a rollout_watch.py capture
      folder (with ep000/, ep001/ ...), so a policy rollout can sit next to another one
  .venv/bin/python report/make_ppt_media.py grid4 <out.mp4> <title> <front|wrist> <start s> <seconds> <speed> <dir:ep:label> x4
      one camera of four demonstrations from any datasets in a 2 x 2 grid, from <start> for <seconds>, at <speed>
  .venv/bin/python report/make_ppt_media.py strip <episode frame dir> <out.png> <title> <moved: blue|pink> [both|front|wrist] [wrong]
      key moments of a rollout as one image (front on top, wrist below): start, lift, transport, first stacked (or closest approach), last frame;
      the moments come from rel.txt (moved cup minus base cup, every saved step)
  .venv/bin/python report/make_ppt_media.py scenes <dataset dir> <out.png> <title> <front|wrist> <ep> [<ep> ...]
      first frame of each demonstration in a 4-column grid (randomized cup positions and lighting)
  .venv/bin/python report/make_ppt_media.py metric <episode frame dir> <out.png> <title> <blue|pink> <head 1> <text 1> <head 2> <text 2>
      the first-stacked moment and the last frame of one rollout, front | wrist, each with a note (official vs 14-s metric)
  .venv/bin/python report/make_ppt_media.py stills <out.png> <title> <front|wrist> <dir:ep:seconds:label> [...]
      saved rollout frames side by side, one label each (for example the grasp moment of two policies)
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


def rollout_clip(d, cam, step, n):
    """Saved rollout frames resampled to every `step` simulation steps (nearest saved frame)."""
    have = sorted(int(Path(p).stem.split("_")[-1]) for p in glob.glob(f"{d}/{cam}_*.png"))
    out = []
    for i in range(n):
        if i * step > have[-1] + 1:
            break
        k = min(have, key=lambda h: abs(h - i * step))
        out.append(np.asarray(Image.open(f"{d}/{cam}_{k:04d}.png").convert("RGB")))
    return out


def compare(out, title, seconds, speed, specs):
    """seconds: a length from the start ("14") or a window ("8.5-12.5")."""
    start, seconds = (float(x) for x in seconds.split("-")) if "-" in str(seconds) else (0.0, float(seconds))
    seconds -= start
    rows = []
    for spec in specs:
        root, ep, lab = spec.split(":", 2)
        step = max(1, round(2 * speed))                      # 60 fps source -> 30 fps output at <speed>
        n = int(seconds * 60 / step)
        a = int(start * 60 / step)
        if Path(root, f"ep{int(ep):03d}", "front_0000.png").exists():   # rollout frames from rollout_watch.py
            e = Path(root, f"ep{int(ep):03d}")
            f, w = rollout_clip(e, "front", step, a + n)[a:], rollout_clip(e, "wrist", step, a + n)[a:]
        else:
            row = episode_info(root, int(ep))
            f, w = read_clip(root, row, "front", step)[a:a + n], read_clip(root, row, "wrist", step)[a:a + n]
        rows.append((lab, f, w))
    n = max(len(f) for _, f, _ in rows)
    frames = []
    for i in range(n):
        tiles = []
        for lab, f, w in rows:
            j = min(i, len(f) - 1)
            a = side_by_side(np.asarray(Image.fromarray(f[j]).resize((480, 360), Image.LANCZOS)),
                             np.asarray(Image.fromarray(w[j]).resize((480, 360), Image.LANCZOS)))
            strip = Image.new("RGB", (a.width, 40), "#111418")
            dd, size = ImageDraw.Draw(strip), 24
            while size > 12 and dd.textlength(lab, font=ImageFont.truetype(BOLD, size)) > a.width - 24:
                size -= 1
            dd.text((12, 20), lab, font=ImageFont.truetype(BOLD, size), fill="#ffd866", anchor="lm")
            t = Image.new("RGB", (a.width, a.height + 40)); t.paste(strip, (0, 0)); t.paste(a, (0, 40))
            tiles.append(t)
        g = Image.new("RGB", (tiles[0].width, sum(t.height for t in tiles) + 6 * (len(tiles) - 1)), "#111418")
        y = 0
        for t in tiles:
            g.paste(t, (0, y)); y += t.height + 6
        sub = f"played at {speed:g}x speed" if speed != 1 else None
        frames.append(caption(g, title, sub, start + i * max(1, round(2 * speed)) / 60))
    write(frames, out)


def grid4(out, title, cam, start, seconds, speed, specs):
    step = max(1, round(2 * speed))
    clips, labels = [], []
    for spec in specs:
        root, ep, lab = spec.split(":", 2)
        c = read_clip(root, episode_info(root, int(ep)), cam, step)
        a = int(start * 60 / step)
        clips.append(c[a:a + int(seconds * 60 / step)]); labels.append(lab)
    n = max(len(c) for c in clips)
    frames = []
    for i in range(n):
        tiles = [label(Image.fromarray(c[min(i, len(c) - 1)]).resize((480, 360), Image.LANCZOS), lab)
                 for c, lab in zip(clips, labels)]
        g = Image.new("RGB", (966, 726), "#111418")
        for j, t in enumerate(tiles):
            g.paste(t, ((j % 2) * 486, (j // 2) * 366))
        sub = f"{cam} camera, played at {speed:g}x speed" if speed != 1 else f"{cam} camera"
        frames.append(caption(g, title, sub, start + i * step / 60))
    write(frames, out)


def events(d, moved):
    """(step, label) of the key moments of one rollout, from rel.txt (blue minus pink: x, y, z in m)."""
    s = 1 if moved == "blue" else -1
    rows = [list(map(float, l.split())) for l in Path(d, "rel.txt").read_text().splitlines() if l.strip()]
    steps = [int(r[0]) for r in rows]
    ok = [((r[1] ** 2 + r[2] ** 2) ** .5 <= 0.02 and 0.08 <= s * r[3] <= 0.10) for r in rows]
    lift = next((i for i, r in enumerate(rows) if s * r[3] > 0.03), None)
    first = next((i for i, v in enumerate(ok) if v), None)
    out = [(steps[0], "Start")]
    if lift is not None:
        out.append((steps[lift], "Cup lifted"))
        end = first if first is not None else len(rows) - 1
        out.append((steps[(lift + end) // 2], "Transport"))
    if first is not None:
        out.append((steps[first], "First stacked"))
    out.append((steps[-1], "Last frame" + (" (still stacked)" if ok[-1] else " (not stacked)")))
    return out


def strip(d, out, title, moved, cam="both", wrong=False):
    """Key moments in one image; cam "both" puts the front camera on top and the wrist camera below.
    wrong: the instruction asked for the other direction, so the stack is labeled as wrong."""
    ev = events(d, moved)
    if wrong:
        other = "pink" if moved == "blue" else "blue"
        ev = [(st, f"{moved.capitalize()} on {other} (wrong way)" if lab == "First stacked" else
               lab.replace("(still stacked)", f"({moved} still on {other})")) for st, lab in ev]
    if len(ev) < 4:                                           # never lifted: add evenly spaced moments
        a, b = ev[0][0], ev[-1][0]
        ev = [ev[0]] + [(a + (b - a) * k // 4, "") for k in (1, 2, 3)] + [ev[-1]]
    cams = ("front", "wrist") if cam == "both" else (cam,)
    have = sorted(int(Path(p).stem.split("_")[-1]) for p in glob.glob(f"{d}/front_*.png"))
    head, W, H, G = 64, 480, 360, 12
    tiles = []
    for step, lab in ev:
        k = min(have, key=lambda h: abs(h - step))
        t = Image.new("RGB", (W, head + len(cams) * H + (len(cams) - 1) * 6), "white")
        for j, c in enumerate(cams):
            t.paste(Image.open(f"{d}/{c}_{k:04d}.png").convert("RGB").resize((W, H), Image.LANCZOS), (0, head + j * (H + 6)))
        dd = ImageDraw.Draw(t)
        dd.text((6, 30), f"{k / 60:.1f} s", font=ImageFont.truetype(BOLD, 26), fill="#191919", anchor="lm")
        dd.text((96, 30), lab, font=ImageFont.truetype(FONT, 24), fill="#444444", anchor="lm")
        tiles.append(t)
    w = len(tiles) * W + (len(tiles) - 1) * G
    img = Image.new("RGB", (w, tiles[0].height + 56), "white")
    dd = ImageDraw.Draw(img)
    size = 28
    while size > 14 and dd.textlength(title, font=ImageFont.truetype(BOLD, size)) > w - 12:
        size -= 1
    dd.text((6, 26), title, font=ImageFont.truetype(BOLD, size), fill="#191919", anchor="lm")
    for i, t in enumerate(tiles):
        img.paste(t, (i * (W + G), 56))
    img.save(out, dpi=(200, 200))
    print("saved", out, [(round(s / 60, 1), l) for s, l in ev])

def first_frame(root, row, cam):
    key = f"observation.images.{cam}"
    path = f"{root}/videos/{key}/chunk-{row[f'videos/{key}/chunk_index']:03d}/file-{row[f'videos/{key}/file_index']:03d}.mp4"
    t0 = row[f"videos/{key}/from_timestamp"]
    with av.open(path) as c:
        s = c.streams.video[0]
        c.seek(int(max(t0 - 1.0, 0) / s.time_base), stream=s, backward=True)
        for f in c.decode(s):
            if float(f.pts * s.time_base) >= t0 - 1e-3:
                return f.to_image()


def scenes(root, out, title, cam, eps):
    W, H, G, head = 480, 360, 8, 56
    cols = 4
    rows = (len(eps) + cols - 1) // cols
    img = Image.new("RGB", (cols * W + (cols - 1) * G, head + rows * (H + G) - G), "white")
    d = ImageDraw.Draw(img)
    size = 28
    while size > 14 and d.textlength(title, font=ImageFont.truetype(BOLD, size)) > img.width - 12:
        size -= 1
    d.text((6, 26), title, font=ImageFont.truetype(BOLD, size), fill="#191919", anchor="lm")
    for i, ep in enumerate(eps):
        t = label(first_frame(root, episode_info(root, ep), cam).convert("RGB").resize((W, H), Image.LANCZOS), f"episode {ep}")
        img.paste(t, ((i % cols) * (W + G), head + (i // cols) * (H + G)))
    img.save(out, dpi=(200, 200))
    print("saved", out, img.size)


def wrap(d, text, font, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if d.textlength(t, font=font) <= width:
            cur = t
        else:
            lines.append(cur); cur = w
    return lines + [cur]


def metric(d, out, title, moved, notes):
    """Two moments of one rollout (first stacked, last frame), each row front | wrist with a note on the left.
    notes: four strings: heading and text for the first-stacked row, heading and text for the last-frame row."""
    rows = [list(map(float, l.split())) for l in Path(d, "rel.txt").read_text().splitlines() if l.strip()]
    sg = 1 if moved == "blue" else -1
    first = next(int(r[0]) for r in rows if (r[1] ** 2 + r[2] ** 2) ** .5 <= 0.02 and 0.08 <= sg * r[3] <= 0.10)
    have = sorted(int(Path(p).stem.split("_")[-1]) for p in glob.glob(f"{d}/front_*.png"))
    W, H, G, L, head = 560, 420, 10, 500, 64
    img = Image.new("RGB", (L + 2 * W + 2 * G, head + 2 * H + G), "white")
    dd = ImageDraw.Draw(img)
    size = 30
    while size > 14 and dd.textlength(title, font=ImageFont.truetype(BOLD, size)) > img.width - 12:
        size -= 1
    dd.text((6, 30), title, font=ImageFont.truetype(BOLD, size), fill="#191919", anchor="lm")
    for j, (step, color) in enumerate(((first, "#1a7f37"), (have[-1], "#cf222e"))):
        k = min(have, key=lambda h: abs(h - step))
        y = head + j * (H + G)
        dd.rectangle((0, y, 10, y + H), fill=color)
        dd.text((26, y + 34), f"t = {k / 60:.1f} s", font=ImageFont.truetype(BOLD, 34), fill="#191919", anchor="lm")
        yy = y + 78
        for line in wrap(dd, notes[2 * j], ImageFont.truetype(BOLD, 28), L - 50):
            dd.text((26, yy), line, font=ImageFont.truetype(BOLD, 28), fill=color); yy += 36
        yy += 10
        for line in wrap(dd, notes[2 * j + 1], ImageFont.truetype(FONT, 26), L - 50):
            dd.text((26, yy), line, font=ImageFont.truetype(FONT, 26), fill="#333333"); yy += 34
        for i, c in enumerate(("front", "wrist")):
            im = Image.open(f"{d}/{c}_{k:04d}.png").convert("RGB").resize((W, H), Image.LANCZOS)
            x = L + G + i * (W + G)
            img.paste(im, (x, y))
            dd.rectangle((x, y, x + W - 1, y + H - 1), outline=color, width=6)
    img.save(out, dpi=(200, 200))
    print("saved", out, img.size, "first stacked at", round(first / 60, 2), "s")


def stills(out, title, cam, specs):
    """One saved rollout frame per spec (dir:ep:seconds:label) side by side, each with a label above it."""
    W, H, G, head, lab_h = 800, 600, 16, 60, 52
    img = Image.new("RGB", (len(specs) * W + (len(specs) - 1) * G, head + lab_h + H), "white")
    dd = ImageDraw.Draw(img)

    def fit(text, path, size, width):
        while size > 12 and dd.textlength(text, font=ImageFont.truetype(path, size)) > width:
            size -= 1
        return ImageFont.truetype(path, size)

    dd.text((6, 30), title, font=fit(title, BOLD, 32, img.width - 12), fill="#191919", anchor="lm")
    for i, spec in enumerate(specs):
        root, ep, sec, lab = spec.split(":", 3)
        d = Path(root, f"ep{int(ep):03d}")
        have = sorted(int(Path(q).stem.split("_")[-1]) for q in glob.glob(f"{d}/{cam}_*.png"))
        k = min(have, key=lambda h: abs(h - float(sec) * 60))
        x = i * (W + G)
        dd.text((x + 4, head + lab_h // 2), lab, font=fit(lab, BOLD, 28, W - 8), fill="#191919", anchor="lm")
        img.paste(Image.open(f"{d}/{cam}_{k:04d}.png").convert("RGB").resize((W, H), Image.LANCZOS), (x, head + lab_h))
    img.save(out, dpi=(200, 200))
    print("saved", out, img.size)


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    if cmd == "demo":
        demo(a[0], int(a[1]), a[2], a[3] if len(a) > 3 else None)
    elif cmd == "rollout":
        rollout(a[0], a[1], a[2], a[3] if len(a) > 3 else None)
    elif cmd == "stills":
        stills(a[0], a[1], a[2], a[3:])
    elif cmd == "metric":
        metric(a[0], a[1], a[2], a[3], a[4:8])
    elif cmd == "scenes":
        scenes(a[0], a[1], a[2], a[3], [int(x) for x in a[4:]])
    elif cmd == "strip":
        strip(a[0], a[1], a[2], a[3], a[4] if len(a) > 4 else "both", len(a) > 5 and a[5] == "wrong")
    elif cmd == "grid4":
        grid4(a[0], a[1], a[2], float(a[3]), float(a[4]), float(a[5]), a[6:10])
    elif cmd == "compare":
        compare(a[0], a[1], a[2], float(a[3]), a[4:])
    elif cmd == "grid":
        grid(a[0], a[1], a[2], [int(x) for x in a[3:7]])
    else:
        sys.exit(__doc__)
