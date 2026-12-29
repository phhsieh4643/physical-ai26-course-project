"""Find where an episode ends in captured frames: the env resets after success, so the front camera jumps."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image

def end_step(d, thr=6.0):
    fs = sorted(Path(d).glob("front_*.png"))
    prev = None
    for f in fs:
        a = np.asarray(Image.open(f).convert("L").resize((160, 120)), dtype=np.float32)
        if prev is not None and np.abs(a - prev).mean() > thr:
            return int(f.stem.split("_")[1])  # first frame of the next (reset) episode
        prev = a
    return None

if __name__ == "__main__":
    for d in sys.argv[1:]:
        print(d, end_step(d))
