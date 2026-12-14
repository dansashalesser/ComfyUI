"""Animate the subject: Wan 2.2 I2V on a crop around it, SAM3 track masks, drift lock, seamless loop."""
import json
from pathlib import Path

import cv2
import numpy as np

from .loop import find_loop, loop_features, make_loop
from .video import VideoWriter

WORKFLOWS = Path(__file__).resolve().parent.parent / "workflows"


def crop_box(bbox, width, height, pad):
    """Square crop around the subject bbox, kept inside the image. Returns (left, top, side)."""
    x0, y0, x1, y1 = bbox
    side = min(int(max(x1 - x0, y1 - y0) * pad), width, height)
    left = int(np.clip((x0 + x1) / 2 - side / 2, 0, width - side))
    top = int(np.clip((y0 + y1) / 2 - side / 2, 0, height - side))
    return left, top, side


def wan_length(frames):
    """Wan needs 4k+1 frames."""
    return 4 * max(1, round((frames - 1) / 4)) + 1


def anchor(mask):
    """Horizontal centroid and lowest occupied row (the planted paw) of a mask."""
    ys, xs = np.nonzero(mask > 0.5)
    if len(xs) == 0:
        return None
    rows = np.bincount(ys, minlength=mask.shape[0])
    occupied = np.nonzero(rows >= 3)[0]
    return float(xs.mean()), float(occupied.max() if len(occupied) else ys.max())


def drift_lock(frames, masks, smooth=9):
    """Translate every frame so the subject's centroid x and paw line match frame 0."""
    anchors = [anchor(m) for m in masks]
    valid = [a for a in anchors if a is not None]
    if not valid:
        raise RuntimeError("SAM3 lost the subject in every generated frame")
    filled = [a if a is not None else valid[0] for a in anchors]
    cx = np.array([a[0] for a in filled])
    paw = np.array([a[1] for a in filled])
    pad = smooth // 2
    cx_smooth = np.convolve(np.pad(cx, pad, mode="edge"), np.ones(smooth) / smooth, mode="valid")
    h, w = masks.shape[1:3]
    out_f, out_m = [], []
    for k in range(len(frames)):
        shift = np.float32([[1, 0, cx_smooth[0] - cx_smooth[k]], [0, 1, paw[0] - paw[k]]])
        out_f.append(cv2.warpAffine(frames[k], shift, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
        out_m.append(cv2.warpAffine(masks[k], shift, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0))
    return np.stack(out_f), np.stack(out_m)


def run(cfg, comfy, prep, stage_dir):
    scfg, gen = cfg["subject"], cfg["subject"]["gen"]
    height, width = prep["image"].shape[:2]
    left, top, side = crop_box(prep["bbox"], width, height, scfg["crop_pad"])
    size = gen["size"] // 32 * 32
    crop = cv2.resize(prep["image"][top:top + side, left:left + side], (size, size), interpolation=cv2.INTER_AREA)

    name = comfy.upload(crop, "trippy_subject_crop.png")
    out = comfy.run(
        WORKFLOWS / "subject.api.json",
        {
            "IN_image": {"image": name},
            "IN_prompt": {"text": scfg["prompt"]},
            "IN_negative": {"text": scfg["negative"]},
            "IN_latent": {"width": size, "height": size, "length": wan_length(gen["frames"])},
            "IN_sampler": {"seed": gen["seed"], "steps": gen["steps"], "cfg": gen["cfg"], "sampler_name": gen["sampler"]},
            "IN_shift": {"shift": gen["shift"]},
            "IN_mask_prompt": {"text": scfg["mask_prompt"]},
            "IN_track": {"detection_threshold": scfg["mask_threshold"]},
        },
        label="subject video + masks",
    )
    np.savez_compressed(stage_dir / "gen.npz", frames=np.stack(out["OUT_frames"]), masks=np.stack([m[..., 0] for m in out["OUT_masks"]]))
    (stage_dir / "meta.json").write_text(json.dumps({"crop": [left, top, side]}))


def build(cfg, stage_dir):
    """Drift lock + seamless loop from the cached generation. Cheap, so it re-runs every time and loop knobs never regenerate."""
    lcfg = cfg["subject"]["loop"]
    data = np.load(stage_dir / "gen.npz")
    frames, masks = drift_lock(data["frames"].astype(np.float32) / 255.0, data["masks"].astype(np.float32) / 255.0)
    i, j = find_loop(loop_features(frames, masks), lcfg["min_cycle_frames"], lcfg["crossfade"])
    print(f"  [subject] loop frames {i}..{j - 1} of {len(frames)} ({j - i} frames)", flush=True)
    looped = make_loop(np.concatenate([frames, masks[..., None]], axis=-1), i, j, lcfg["crossfade"])
    write_preview(stage_dir / "loop_preview.mp4", looped, cfg["output"]["fps"])
    meta = json.loads((stage_dir / "meta.json").read_text())
    return {"frames": looped[..., :3], "masks": looped[..., 3], **meta}


def write_preview(path, looped, fps, repeats=3):
    """Loop over a gray backdrop, plus the mask, side by side, so the matte and the seam are easy to judge."""
    n, h, w = looped.shape[:3]
    writer = VideoWriter(path, w * 2, h, fps)
    for _ in range(repeats):
        for k in range(n):
            a = looped[k, ..., 3:4]
            over = looped[k, ..., :3] * a + 0.5 * (1 - a)
            writer.write(np.concatenate([over, np.repeat(a, 3, axis=-1)], axis=1))
    writer.close()
