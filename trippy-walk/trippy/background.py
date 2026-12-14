"""Psychedelic background: procedural effects on the clean plate, optionally on top of an AI-animated plate."""
import math
from pathlib import Path

import cv2
import numpy as np

from .loop import find_loop, fit_loop, loop_features, make_loop, pingpong
from .subject import wan_length

WORKFLOWS = Path(__file__).resolve().parent.parent / "workflows"


def snap_period(period, seconds):
    """Nearest period that divides the clip, so every effect is back at its start on the last frame."""
    return seconds / max(1, round(seconds / period))


def _hsv(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2HSV)


def _rgb(hsv):
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def hue_cycle(img, ctx, phase, degrees=360.0, **_):
    hsv = _hsv(img)
    hsv[..., 0] = (hsv[..., 0] + degrees * phase / (2 * math.pi)) % 360.0
    return _rgb(hsv)


def saturation_pulse(img, ctx, phase, amount=0.25, **_):
    hsv = _hsv(img)
    hsv[..., 1] = np.clip(hsv[..., 1] * (1 + amount * math.sin(phase)), 0.0, 1.0)
    return _rgb(hsv)


def liquid_warp(img, ctx, phase, amplitude=12.0, scale=0.012, **_):
    xx, yy = ctx["xx"], ctx["yy"]
    k = 2 * math.pi * scale
    dx = amplitude * np.sin(k * yy + phase) + 0.5 * amplitude * np.sin(k * 0.6 * (xx + yy) - 2 * phase)
    dy = amplitude * np.cos(k * xx - phase) + 0.5 * amplitude * np.sin(k * 0.8 * (xx - yy) + 2 * phase)
    return cv2.remap(img, xx + dx, yy + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def breathe_zoom(img, ctx, phase, amount=0.03, center=(0.5, 0.4), **_):
    xx, yy = ctx["xx"], ctx["yy"]
    cx, cy = center[0] * ctx["w"], center[1] * ctx["h"]
    zoom = 1 + amount * (0.5 - 0.5 * math.cos(phase))
    return cv2.remap(img, cx + (xx - cx) / zoom, cy + (yy - cy) / zoom, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def swirl(img, ctx, phase, strength=0.6, radius=0.25, center=(0.5, 0.35), **_):
    xx, yy = ctx["xx"], ctx["yy"]
    cx, cy = center[0] * ctx["w"], center[1] * ctx["h"]
    dx, dy = xx - cx, yy - cy
    falloff = np.clip(1 - np.hypot(dx, dy) / (radius * min(ctx["w"], ctx["h"])), 0.0, 1.0) ** 2
    theta = strength * math.sin(phase) * falloff
    c, s = np.cos(theta), np.sin(theta)
    return cv2.remap(img, cx + c * dx - s * dy, cy + s * dx + c * dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


EFFECTS = {f.__name__: f for f in (hue_cycle, saturation_pulse, liquid_warp, breathe_zoom, swirl)}


def parse_effects(effects, seconds):
    parsed = []
    for item in effects or []:
        (name, params), = item.items()
        if name not in EFFECTS:
            raise ValueError(f"unknown background effect '{name}'; available: {', '.join(EFFECTS)}")
        params = dict(params or {})
        period = snap_period(params.pop("period", seconds), seconds)
        parsed.append((EFFECTS[name], period, params))
    return parsed


def gen_dims(width, height, size):
    """Generation size with the plate's aspect and about size*size pixels, in multiples of 32."""
    scale = math.sqrt(size * size / (width * height))
    return max(32, round(width * scale / 32) * 32), max(32, round(height * scale / 32) * 32)


def run_ai(cfg, comfy, prep, stage_dir):
    acfg, gen = cfg["background"]["ai"], cfg["subject"]["gen"]
    top = int(cfg["ground"]["top"] * prep["plate"].shape[0])
    wall = prep["plate"][:top]
    gw, gh = gen_dims(wall.shape[1], wall.shape[0], acfg["size"])
    name = comfy.upload(cv2.resize(wall, (gw, gh), interpolation=cv2.INTER_AREA), "trippy_bg_plate.png")
    out = comfy.run(
        WORKFLOWS / "i2v.api.json",
        {
            "IN_image": {"image": name},
            "IN_prompt": {"text": acfg["prompt"]},
            "IN_negative": {"text": acfg["negative"]},
            "IN_latent": {"width": gw, "height": gh, "length": wan_length(acfg["frames"])},
            "IN_sampler": {"seed": acfg["seed"], "steps": gen["steps"], "cfg": gen["cfg"], "sampler_name": gen["sampler"]},
            "IN_shift": {"shift": gen["shift"]},
        },
        label="AI background",
    )
    np.savez_compressed(stage_dir / "gen.npz", frames=np.stack(out["OUT_frames"]))


def build_ai(cfg, stage_dir):
    """Loop the cached AI background. Cheap, so loop knobs never regenerate."""
    lcfg = cfg["background"]["ai"]["loop"]
    frames = np.load(stage_dir / "gen.npz")["frames"].astype(np.float32) / 255.0
    if lcfg["mode"] == "pingpong":
        print(f"  [background] AI ping-pong loop over {len(frames)} frames", flush=True)
        return pingpong(frames)
    if lcfg["mode"] != "cut":
        raise SystemExit(f"background.ai.loop.mode must be 'pingpong' or 'cut', got {lcfg['mode']!r}")
    i, j = find_loop(loop_features(frames), lcfg["min_cycle_frames"], lcfg["crossfade"])
    print(f"  [background] AI loop frames {i}..{j - 1} of {len(frames)}", flush=True)
    return make_loop(frames, i, j, lcfg["crossfade"])


class Background:
    def __init__(self, cfg, plate, top, total_frames, ai_frames=None):
        self.h, self.w = plate.shape[:2]
        self.top = top
        self.seconds = cfg["output"]["seconds"]
        self.effects = parse_effects(cfg["background"]["effects"], self.seconds)
        self.static = self._fill(plate[:top].astype(np.float32) / 255.0)
        self.ai = fit_loop(ai_frames, total_frames, blend=True) if ai_frames is not None else None
        yy, xx = np.mgrid[0:self.h, 0:self.w].astype(np.float32)
        self.ctx = {"xx": xx, "yy": yy, "w": self.w, "h": self.h}

    def _fill(self, wall):
        """Wall resized to plate width, mirrored downward so warps near the ground line never pull in sidewalk."""
        wall = cv2.resize(wall, (self.w, self.top), interpolation=cv2.INTER_LINEAR)
        return cv2.copyMakeBorder(wall, 0, self.h - self.top, 0, 0, cv2.BORDER_REFLECT)

    def frame(self, index, t):
        img = self.static if self.ai is None else self._fill(self.ai[index % len(self.ai)])
        for effect, period, params in self.effects:
            img = effect(img, self.ctx, 2 * math.pi * t / period, **params)
        return img
