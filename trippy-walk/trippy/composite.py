"""Stack the layers per frame: background, treadmill ground, contact shadow, subject."""
import subprocess

import cv2
import numpy as np

from pathlib import Path

from .loop import fit_loop
from .video import VideoWriter


def contact_shadow(shape, bbox, strength, blur):
    """Soft ellipse under the subject's paws, as a darkening factor in [0, strength]."""
    h, w = shape
    x0, _, x1, y1 = bbox
    bw = x1 - x0
    shadow = np.zeros((h, w), np.float32)
    cv2.ellipse(shadow, ((x0 + x1) // 2, y1 - 2), (int(bw * 0.45), max(4, int(bw * 0.06))), 0, 0, 360, 1.0, -1)
    k = blur | 1
    return cv2.GaussianBlur(shadow, (k, k), 0) * strength


def subject_layers(subject, total_frames, erode, feather, fit):
    """Subject loop scaled back to the crop size, with a clean feathered alpha.

    fit=True stretches the loop to tile the clip exactly, so the whole video loops.
    """
    left, top, side = subject["crop"]
    clip = np.concatenate([subject["frames"], subject["masks"][..., None]], axis=-1)
    if fit:
        clip = fit_loop(clip, total_frames)
    kernel = np.ones((3, 3), np.uint8)
    rgb, alpha = [], []
    for f in clip:
        m = f[..., 3]
        if erode:
            m = cv2.erode(m, kernel, iterations=erode)
        m = cv2.resize(m, (side, side), interpolation=cv2.INTER_LINEAR)
        if feather:
            m = cv2.GaussianBlur(m, (0, 0), feather)
        rgb.append(cv2.resize(f[..., :3], (side, side), interpolation=cv2.INTER_LINEAR))
        alpha.append(np.clip(m, 0.0, 1.0)[..., None])
    return (left, top, side), rgb, alpha


class Compositor:
    """Stacks one output frame from a background frame: treadmill ground, contact shadow, subject. Frame `f` is the
    global frame index, so ground and subject stay in step whether the video is written whole or in chunks."""

    def __init__(self, cfg, prep, subject, gtop, ground, total, loop_whole):
        ccfg = cfg["composite"]
        self.fps, self.crf = cfg["output"]["fps"], cfg["output"].get("crf", 17)
        self.h, self.w = prep["image"].shape[:2]
        self.gtop, self.ground = gtop, ground
        self.shadow = contact_shadow((self.h, self.w), prep["bbox"], ccfg["shadow_strength"], ccfg["shadow_blur"])[gtop:, :, None]
        (self.left, self.top, self.side), self.rgb, self.alpha = subject_layers(
            subject, total, ccfg["matte_erode"], ccfg["matte_feather"], loop_whole)

    def frame(self, bg, f):
        frame = bg.copy()
        frame[self.gtop:] = self.ground.frame(f / self.fps) * (1 - self.shadow)
        k = f % len(self.rgb)
        region = frame[self.top:self.top + self.side, self.left:self.left + self.side]
        region[:] = region * (1 - self.alpha[k]) + self.rgb[k] * self.alpha[k]
        return frame

    def matte(self, f):
        matte = np.zeros((self.h, self.w, 3), np.float32)
        matte[self.top:self.top + self.side, self.left:self.left + self.side] = self.alpha[f % len(self.alpha)]
        return matte


def render(cfg, prep, subject, timeline, gtop, ground, out_path, alpha_path=None, loop_whole=True):
    total = timeline.total
    comp = Compositor(cfg, prep, subject, gtop, ground, total, loop_whole)
    writer = VideoWriter(out_path, comp.w, comp.h, comp.fps, crf=comp.crf)
    alpha_writer = VideoWriter(alpha_path, comp.w, comp.h, comp.fps) if alpha_path else None
    for f in range(total):
        writer.write(comp.frame(timeline.frame(f), f))
        if alpha_writer:
            alpha_writer.write(comp.matte(f))
    writer.close()
    if alpha_writer:
        alpha_writer.close()
    return total


def render_chunk(comp, part, f0, path):
    """One background part (starting at global frame f0) composited into its own video file. Written under a
    temporary name and renamed when complete, so a chunk file that exists is always whole."""
    tmp = path.with_name(path.stem + ".partial.mp4")
    writer = VideoWriter(tmp, comp.w, comp.h, comp.fps, crf=comp.crf)
    for i in range(part.frames):
        writer.write(comp.frame(part.frame(i), f0 + i))
    writer.close()
    if hasattr(part, "release"):
        part.release()
    tmp.replace(path)


def concat_chunks(paths, out_path):
    """Join chunk files into one video without re-encoding (a stream copy: seconds, even for hours of video)."""
    out_path = Path(out_path)
    listing = out_path.with_name(out_path.stem + ".chunks.txt")
    listing.write_text("".join(f"file '{Path(p).resolve()}'\n" for p in paths))
    tmp = out_path.with_name(out_path.stem + ".partial.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
                    "-c", "copy", "-movflags", "+faststart", str(tmp)], check=True)
    tmp.replace(out_path)
