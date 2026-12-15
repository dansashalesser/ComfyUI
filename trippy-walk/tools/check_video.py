"""Quick checks on a rendered video, streamed so hours-long files are fine.

    check_video.py VIDEO --sheet OUT.png [--every N] [--cols 3]   contact sheet + wall brightness per sample
    check_video.py VIDEO --joins F1 F2 ...                         frame-to-frame change at given frames vs the median

Wall brightness is mean L (Lab) of the top 60% of the frame, where the background is.
"""
import argparse

import cv2
import numpy as np


def frames(path):
    cap = cv2.VideoCapture(str(path))
    i = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        yield i, img
        i += 1
    cap.release()


def wall_l(img):
    top = img[: int(img.shape[0] * 0.6)].astype(np.float32) / 255
    return float(cv2.cvtColor(top, cv2.COLOR_BGR2Lab)[..., 0].mean())


def sheet(path, out, every, cols):
    tiles, notes = [], []
    for i, img in frames(path):
        if i % every:
            continue
        notes.append(f"{i}:{wall_l(img):.0f}")
        t = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA)
        cv2.putText(t, str(i), (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        tiles.append(t)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(out, np.concatenate([np.concatenate(tiles[i:i + cols], 1) for i in range(0, len(tiles), cols)], 0))
    print("wall L:", " ".join(notes))


def joins(path, at):
    want = set(at)
    steps, at_join, prev = [], {}, None
    for i, img in frames(path):
        small = cv2.resize(img, (img.shape[1] // 4, img.shape[0] // 4), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        top = small[: int(small.shape[0] * 0.6)]
        if prev is not None:
            d = float(np.abs(top - prev).mean())
            steps.append(d)
            if i in want:
                at_join[i] = d
        prev = top
    s = np.array(steps)
    print(f"{len(s) + 1} frames; median step {np.median(s):.4f}, p95 {np.percentile(s, 95):.4f}, max {s.max():.4f}")
    if at_join:
        print("join steps:", " ".join(f"{k}:{v:.4f}" for k, v in sorted(at_join.items())), f"| worst {max(at_join.values()):.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--sheet")
    ap.add_argument("--every", type=int, default=240)
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--joins", type=int, nargs="*")
    a = ap.parse_args()
    if a.sheet:
        sheet(a.video, a.sheet, a.every, a.cols)
    if a.joins is not None:
        joins(a.video, a.joins)
