"""Fig. 2 of the English report: one episode shown in the LeRobot Dataset Visualizer (course guide 5.4.5).

Opens https://lerobot-visualize-dataset.hf.space/<repo_id>/episode_<n> (the app behind
https://huggingface.co/spaces/lerobot/visualize_dataset) in headless Chromium, pauses playback, screenshots the
page at the first and the last frame, and composes (a) first frame, (b) last frame, (c) action/state curves.
The dataset must be public on the Hugging Face Hub.

usage: python3 report/make_fig2_visualizer.py [repo_id] [episode] [out.png] [--raw DIR] [--size WxH --scale S]
  defaults: OAO4643/cup_slow 0 report/figures/en/fig02_demonstration_example.png
  --raw DIR: also keep the full-page screenshots (<DIR>/<name>_ep<n>_{first,last}.png) and skip composing
             when --size is given (used for presentation screenshots, e.g. --size 1600x900 --scale 2).
needs: chromium (snap), system python3 with websocket-client and Pillow.
"""
import argparse
import base64
import itertools
import json
import os
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

import websocket
from PIL import Image, ImageDraw, ImageFont

APP = "https://lerobot-visualize-dataset.hf.space"
# snap Chromium can only write below ~/snap/chromium; the profile is removed after each run
PROFILE = Path.home() / "snap/chromium/common/lerobot_viz_profile"
FONT = "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"
BOLD = "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"
# crop boxes in CSS px for a 1000 px wide window with the episode list hidden
HEADER = (60, 62, 350, 112)     # LeRobot logo, repo id, episode
CAMS = (63, 126, 936, 479)      # wrist and front camera cards
CHARTS = (63, 662, 982, 1186)   # "action" and "action, observation.state" chart cards


class Browser:
    def __init__(self, width, height, scale, port=9333):
        shutil.rmtree(PROFILE, ignore_errors=True)
        # window size and scale come from launch flags: Emulation.setDeviceMetricsOverride and
        # captureBeyondViewport both leave the recharts SVG curves out of the screenshot
        self.proc = subprocess.Popen(
            ["chromium", "--headless=new", "--disable-gpu", "--hide-scrollbars", "--mute-audio",
             f"--remote-debugging-port={port}", "--remote-allow-origins=*", f"--user-data-dir={PROFILE}",
             f"--window-size={width},{height}", f"--force-device-scale-factor={scale}", "about:blank"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(120):
            try:
                tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json"))
                page = next(t for t in tabs if t["type"] == "page")
                break
            except Exception:
                time.sleep(0.5)
        self.ws = websocket.create_connection(page["webSocketDebuggerUrl"], suppress_origin=True, timeout=120)
        self.ids = itertools.count(1)

    def send(self, method, **params):
        i = next(self.ids)
        self.ws.send(json.dumps({"id": i, "method": method, "params": params}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get("id") == i:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg.get("result", {})

    def js(self, expr):
        r = self.send("Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=True)
        if "exceptionDetails" in r:
            raise RuntimeError(r["exceptionDetails"])
        return r["result"].get("value")

    def key(self, key, code, keycode):
        for t in ("keyDown", "keyUp"):
            self.send("Input.dispatchKeyEvent", type=t, key=key, code=code, windowsVirtualKeyCode=keycode)

    def shot(self, path):
        data = self.send("Page.captureScreenshot", format="png")["data"]
        Path(path).write_bytes(base64.b64decode(data))

    def close(self):
        self.ws.close()
        self.proc.terminate()
        self.proc.wait(timeout=20)
        shutil.rmtree(PROFILE, ignore_errors=True)


SEEK = """((t) => {
  const r = document.querySelector('input[type=range]');
  Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(r, String(t));
  r.dispatchEvent(new Event('input', {bubbles: true}));
  r.dispatchEvent(new Event('change', {bubbles: true}));
})(%s)"""
VIDEO_T = "[...document.querySelectorAll('video')].map(v => +v.currentTime.toFixed(3))"


def capture(repo, ep, prefix, width=1000, height=1500, scale=3, hide_list=True):
    """Screenshot the visualizer at the first and the last frame; returns the two paths and the duration (s)."""
    b = Browser(width, height, scale)
    try:
        b.send("Page.enable")
        b.send("Page.navigate", url=f"{APP}/{repo}/episode_{ep}")
        time.sleep(25)                                     # dataset metadata, parquet and both videos
        if hide_list:
            b.js("document.querySelector('button[aria-label=\"Hide episode list\"]')?.click()")
            time.sleep(1)
        if not b.js("[...document.querySelectorAll('video')].every(v => v.paused)"):
            b.key(" ", "Space", 32)                        # pause playback
            time.sleep(1)
        tmax = float(b.js("document.querySelector('input[type=range]').max"))
        paths = []
        for tag, t, step in (("first", 0, ("ArrowLeft", 37)), ("last", tmax, ("ArrowRight", 39))):
            b.js(SEEK % t)
            time.sleep(4)
            for _ in range(3):                             # land exactly on frame 0 / the last frame
                b.key(step[0], step[0], step[1])
                time.sleep(0.5)
            time.sleep(3)
            print(tag, "video time", b.js(VIDEO_T), "of", round(tmax, 3))
            paths.append(f"{prefix}_{tag}.png")
            b.shot(paths[-1])
        return paths, tmax
    finally:
        b.close()


def compose(first, last, scale, out, n_frames, fps, width=3000):
    first, last = Image.open(first).convert("RGB"), Image.open(last).convert("RGB")
    pad, gap, lab = 20, 40, 70

    def crop(im, box):
        return im.crop(tuple(round(v * scale) for v in box))

    def fit(im, w):
        return im.resize((round(w), round(im.height * w / im.width)), Image.LANCZOS)

    cam_w = (width - 2 * pad - gap) / 2
    cam_a, cam_b = fit(crop(first, CAMS), cam_w), fit(crop(last, CAMS), cam_w)
    charts = fit(crop(last, CHARTS), width - 2 * pad)
    header = crop(first, HEADER)
    header = fit(header, header.width * 0.62)
    canvas = Image.new("RGB", (width, round(2 * pad + header.height + 10 + 2 * lab + cam_a.height + 30 + charts.height)),
                       "white")
    d = ImageDraw.Draw(canvas)
    f_lab, f_bold = ImageFont.truetype(FONT, 46), ImageFont.truetype(BOLD, 46)

    def label(x, y, tag, text):
        d.text((x, y + lab - 16), tag, font=f_bold, fill="#1f2328", anchor="ls")
        d.text((x + d.textlength(tag + " ", font=f_bold), y + lab - 16), text, font=f_lab, fill="#1f2328", anchor="ls")

    y = pad
    canvas.paste(header, (pad, y))
    y += header.height + 10
    last_i = n_frames - 1
    label(pad, y, "(a)", f"First frame (frame 0 / {last_i}, 0.00 s)")
    label(round(pad + cam_w + gap), y, "(b)", f"Last frame (frame {last_i} / {last_i}, {last_i / fps:.2f} s)")
    y += lab
    canvas.paste(cam_a, (pad, y))
    canvas.paste(cam_b, (round(pad + cam_w + gap), y))
    y += cam_a.height + 30
    label(pad, y, "(c)", "Action and state curves of the episode (cursor at the last frame)")
    canvas.paste(charts, (pad, y + lab))
    canvas.save(out, dpi=(300, 300))
    print("saved", out, canvas.size)


def dataset_fps(repo):
    info = json.load(urllib.request.urlopen(f"https://huggingface.co/datasets/{repo}/resolve/main/meta/info.json"))
    return info["fps"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("repo", nargs="?", default="OAO4643/cup_slow")
    ap.add_argument("episode", nargs="?", type=int, default=0)
    ap.add_argument("out", nargs="?", default="report/figures/en/fig02_demonstration_example.png")
    ap.add_argument("--raw", help="folder for the full-page screenshots (default: a temporary folder)")
    ap.add_argument("--size", help="window WxH for presentation screenshots; skips composing")
    ap.add_argument("--scale", type=float, default=None)
    a = ap.parse_args()
    raw = Path(a.raw or os.environ.get("TMPDIR", "/tmp")) / "lerobot_viz"
    raw.mkdir(parents=True, exist_ok=True)
    prefix = raw / f"{a.repo.split('/')[-1]}_ep{a.episode}"
    if a.size:
        w, h = map(int, a.size.lower().split("x"))
        capture(a.repo, a.episode, f"{prefix}_{w}x{h}", w, h, a.scale or 2, hide_list=False)
    else:
        scale = a.scale or 3
        (first, last), duration = capture(a.repo, a.episode, prefix, scale=scale)
        fps = dataset_fps(a.repo)
        compose(first, last, scale, a.out, round(duration * fps), fps)  # the slider spans n_frames / fps
