"""Stack the layers per frame: background, treadmill ground, contact shadow, subject."""
import cv2
import numpy as np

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


def render(cfg, prep, subject, timeline, gtop, ground, out_path, alpha_path=None, loop_whole=True):
    fps = cfg["output"]["fps"]
    total = timeline.total
    h, w = prep["image"].shape[:2]
    ccfg = cfg["composite"]
    shadow = contact_shadow((h, w), prep["bbox"], ccfg["shadow_strength"], ccfg["shadow_blur"])[gtop:, :, None]
    (left, top, side), rgb, alpha = subject_layers(subject, total, ccfg["matte_erode"], ccfg["matte_feather"], loop_whole)

    writer = VideoWriter(out_path, w, h, fps, crf=cfg["output"].get("crf", 17))
    alpha_writer = VideoWriter(alpha_path, w, h, fps) if alpha_path else None
    for f in range(total):
        t = f / fps
        frame = timeline.frame(f).copy()
        frame[gtop:] = ground.frame(t) * (1 - shadow)
        k = f % len(rgb)
        region = frame[top:top + side, left:left + side]
        region[:] = region * (1 - alpha[k]) + rgb[k] * alpha[k]
        writer.write(frame)
        if alpha_writer:
            matte = np.zeros((h, w, 3), np.float32)
            matte[top:top + side, left:left + side] = alpha[k]
            alpha_writer.write(matte)
    writer.close()
    if alpha_writer:
        alpha_writer.close()
    return total
