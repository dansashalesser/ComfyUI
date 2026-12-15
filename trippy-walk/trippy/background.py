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
    # Travelling waves minus their phase-0 shape, so the warp is zero at the start and end of every period.
    xx, yy = ctx["xx"], ctx["yy"]
    k = 2 * math.pi * scale
    a, b = k * yy, k * 0.6 * (xx + yy)
    c, d = k * xx, k * 0.8 * (xx - yy)
    dx = amplitude * (np.sin(a + phase) - np.sin(a)) + 0.5 * amplitude * (np.sin(b - 2 * phase) - np.sin(b))
    dy = amplitude * (np.cos(c - phase) - np.cos(c)) + 0.5 * amplitude * (np.sin(d + 2 * phase) - np.sin(d))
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


# Every effect is the identity at phase 0, so a segment starts exactly on its base image and ends back on it.
# That is what lets segments and AI transitions be chained without a visible cut.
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


def generate(comfy, wall, acfg, gen, length, label, stage_dir):
    """Wan image-to-video from a wall image (uint8). Saves the raw frames to stage_dir/gen.npz."""
    gw, gh = gen_dims(wall.shape[1], wall.shape[0], acfg["size"])
    name = comfy.upload(cv2.resize(wall, (gw, gh), interpolation=cv2.INTER_AREA), f"trippy_{stage_dir.name}.png")
    out = comfy.run(
        WORKFLOWS / "i2v.api.json",
        {
            "IN_image": {"image": name},
            "IN_prompt": {"text": acfg["prompt"]},
            "IN_negative": {"text": acfg["negative"]},
            "IN_latent": {"width": gw, "height": gh, "length": length},
            "IN_sampler": {"seed": acfg["seed"], "steps": gen["steps"], "cfg": gen["cfg"], "sampler_name": gen["sampler"]},
            "IN_shift": {"shift": gen["shift"]},
        },
        label=label,
    )
    np.savez_compressed(stage_dir / "gen.npz", frames=np.stack(out["OUT_frames"]))


def generate_still(comfy, wall, tcfg, gen, denoise, shift, label, stage_dir):
    """Wan image-to-image on a wall image (uint8): `denoise` 0..1 sets how much is redrawn. One frame, so it runs at
    the wall's own resolution (floored to multiples of 32). Saves stage_dir/gen.npz with frames = [new wall]."""
    h, w = wall.shape[:2]
    gw, gh = max(32, w // 32 * 32), max(32, h // 32 * 32)
    name = comfy.upload(cv2.resize(wall, (gw, gh), interpolation=cv2.INTER_AREA), f"trippy_{stage_dir.name}.png")
    out = comfy.run(
        WORKFLOWS / "img2img.api.json",
        {
            "IN_image": {"image": name},
            "IN_prompt": {"text": tcfg["prompt"]},
            "IN_negative": {"text": tcfg["negative"]},
            "IN_sampler": {"seed": tcfg["seed"], "steps": gen["steps"], "cfg": gen["cfg"],
                           "sampler_name": gen["sampler"], "denoise": denoise},
            "IN_shift": {"shift": shift},
        },
        label=label,
    )
    np.savez_compressed(stage_dir / "gen.npz", frames=np.stack(out["OUT_image"][:1]))


def run_ai(cfg, comfy, prep, stage_dir):
    top = int(cfg["ground"]["top"] * prep["plate"].shape[0])
    acfg = cfg["background"]["ai"]
    generate(comfy, prep["plate"][:top], acfg, cfg["subject"]["gen"], wan_length(acfg["frames"]), "AI background", stage_dir)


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


def as_float(wall):
    """Walls travel down a long chain as uint8 where they came from an AI image (4x smaller, and exact), else as
    float; every consumer reads them through this."""
    return wall.astype(np.float32) / 255.0 if wall.dtype == np.uint8 else wall.astype(np.float32, copy=False)


class Canvas:
    """Frame geometry shared by background parts: full frame size and the ground line."""

    def __init__(self, h, w, top):
        self.h, self.w, self.top = h, w, top
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        self.ctx = {"xx": xx, "yy": yy, "w": w, "h": h}

    def fill(self, wall):
        """Wall (float in [0, 1], or uint8) resized to frame width, mirrored downward so warps near the ground line
        never pull in sidewalk."""
        wall = cv2.resize(as_float(wall), (self.w, self.top), interpolation=cv2.INTER_LINEAR)
        return cv2.copyMakeBorder(wall, 0, self.h - self.top, 0, 0, cv2.BORDER_REFLECT)


class Segment:
    """Procedural effects on a still wall (or a looping AI wall) for a fixed number of frames."""

    def __init__(self, canvas, wall, effects, seconds, fps, ai_frames=None):
        self.canvas, self.fps = canvas, fps
        self.frames = int(round(seconds * fps))
        self.effects = parse_effects(effects, seconds)
        self.wall = wall
        self._static = None
        self.ai = fit_loop(ai_frames, self.frames, blend=True) if ai_frames is not None else None

    @property
    def static(self):
        # Built on first use and dropped by release(), so a 2-hour timeline holds only small walls, not frames.
        if self._static is None:
            self._static = self.canvas.fill(self.wall)
        return self._static

    def release(self):
        self._static = None

    def frame(self, index):
        img = self.static if self.ai is None else self.canvas.fill(self.ai[index % len(self.ai)])
        t = index / self.fps
        for effect, period, params in self.effects:
            img = effect(img, self.canvas.ctx, 2 * math.pi * t / period, **params)
        return img

    def end_wall(self):
        """Where the next part must start. Effects are the identity at the end of every period, so a still segment
        ends exactly on its base wall: the next AI transition then doesn't depend on this segment's length or style."""
        if self.ai is None:
            return self.wall  # static[:top] is exactly fill(wall)[:top], so the next part fills to the same frame
        return self.frame(self.frames)[:self.canvas.top]


def smoothstep(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def skip_opening_pop(ai_frames, look=6, factor=2.5):
    """Wan often holds the input image for a few frames, then jumps to its own take. Start after that jump."""
    steps = np.array([np.abs(ai_frames[k + 1].astype(np.float32) - ai_frames[k]).mean() for k in range(len(ai_frames) - 1)])
    k = int(np.argmax(steps[:look]))
    return k + 1 if steps[k] > factor * np.median(steps) else 0


class Transition:
    """AI frames (uint8) that grow out of the previous part's last wall. Frame `frames` is where the next part starts.

    The AI clip is played on an ease-in/ease-out curve, so the morph starts gently and settles before the next
    segment (whose effects also start from rest), and it dissolves in from the exact start image.
    """

    def __init__(self, canvas, start_wall, ai_frames, seconds, fps, dissolve=0.5):
        self.canvas = canvas
        self.frames = int(round(seconds * fps))
        self.start = canvas.fill(start_wall)
        self.ai = ai_frames[skip_opening_pop(ai_frames):]
        self.dissolve = max(1, int(round(dissolve * fps)))

    def frame(self, index):
        pos = smoothstep(index / self.frames) * (len(self.ai) - 1)
        a = int(pos)
        w = pos - a
        img = self.ai[a].astype(np.float32)  # frames stay uint8 in memory; a 2-minute video holds many transitions
        if w > 0:
            img = (1 - w) * img + w * self.ai[min(a + 1, len(self.ai) - 1)]
        img = self.canvas.fill(img / 255.0)
        mix = smoothstep(index / self.dissolve)
        return img if mix >= 1 else (1 - mix) * self.start + mix * img

    def end_wall(self):
        return self.frame(self.frames)[:self.canvas.top]


class Morph:
    """Procedural transition between two walls: a cross-fade on an ease-in/out curve, through a liquid warp that is
    zero at both ends and strongest in the middle, so the old wall melts into the new one. No AI frames needed."""

    def __init__(self, canvas, start_wall, end_wall, seconds, fps, warp=14.0, scale=0.005):
        self.canvas = canvas
        self.frames = int(round(seconds * fps))
        self.start, self.end = start_wall, end_wall
        self.a = self.b = None
        self.warp, self.scale = warp, scale

    def release(self):
        self.a = self.b = None

    def frame(self, index):
        if self.a is None:
            self.a, self.b = self.canvas.fill(self.start), self.canvas.fill(self.end)
        u = min(max(index / self.frames, 0.0), 1.0)
        s = smoothstep(u)
        img = (1 - s) * self.a + s * self.b
        amp = self.warp * math.sin(math.pi * u) ** 2  # sin²: the warp comes to rest smoothly at both joins
        if amp > 1e-3:
            img = liquid_warp(img, self.canvas.ctx, 2 * math.pi * u, amplitude=amp, scale=self.scale)
        return img

    def end_wall(self):
        return self.end


def wall_stats(img):
    """Brightness (mean L in Lab) and colourfulness (mean chroma) of an RGB float image."""
    lab = cv2.cvtColor(np.clip(as_float(img), 0.0, 1.0), cv2.COLOR_RGB2Lab)
    return np.array([lab[..., 0].mean(), np.hypot(lab[..., 1], lab[..., 2]).mean()], np.float32)


def match_stats(img, src, ref, strength=1.0):
    """Move an image whose stats are `src` toward `ref`: a gamma curve on L (black stays black, white stays white)
    and a chroma gain. `strength` 0..1 blends from no change to a full match."""
    if strength <= 0:
        return img
    lab = cv2.cvtColor(np.clip(img, 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2Lab)
    src_l, ref_l = (min(max(v / 100.0, 0.02), 0.98) for v in (src[0], ref[0]))
    gamma = float(np.clip(math.log(ref_l) / math.log(src_l), 0.35, 2.5)) ** strength
    lab[..., 0] = 100.0 * (lab[..., 0] / 100.0) ** gamma
    lab[..., 1:] *= float(np.clip(ref[1] / max(src[1], 1e-3), 0.5, 2.0)) ** strength
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB), 0.0, 1.0)


def normalize_wall(wall, ref, tolerance=0.5):
    """`wall` pulled back to the reference look; returned unchanged when it already matches (e.g. the original)."""
    wall = as_float(wall)
    src = wall_stats(wall)
    if np.abs(src - ref).max() <= tolerance:
        return wall
    return match_stats(wall, src, ref)


def remix(wall, change, seed, keep_detail=False):
    """Scramble a wall's layout in proportion to `change` (0..1) so Wan has to redraw the composition instead of
    animating the same one again: random mirror, zoom into a random region, tilt, and above 0.6 a kaleidoscope fold.
    Same seed, same remix. With keep_detail the zoom mostly goes out instead (see remix_dense)."""
    if change <= 0:
        return wall
    if keep_detail:
        return remix_dense(wall, change, seed)
    rng = np.random.default_rng(seed)
    h, w = wall.shape[:2]
    img = wall[:, ::-1] if rng.random() < change else wall
    keep = 1.0 - 0.6 * change  # fraction of the wall kept by the zoom
    ch, cw = max(8, int(h * keep)), max(8, int(w * keep))
    y, x = int(rng.integers(0, h - ch + 1)), int(rng.integers(0, w - cw + 1))
    img = cv2.resize(np.ascontiguousarray(img[y:y + ch, x:x + cw]), (w, h), interpolation=cv2.INTER_CUBIC)
    angle = float(rng.uniform(-1, 1)) * 30.0 * change
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0 + abs(math.sin(math.radians(angle))) * w / h * 0.5)
    img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    if change > 0.6:
        left = img[:, :w - w // 2]
        img = np.concatenate([left, img[:, :w // 2][:, ::-1]], axis=1)
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def remix_dense(wall, change, seed):
    """remix that keeps the wall busy. Zooming in on every transition compounds into ever bigger, simpler shapes, so
    here the zoom always goes outward (to 1/(1+0.5c)..1/(1+2c)), the shrunken wall is mirror-tiled at a random
    offset to fill the frame, and the tilt fills its corners by reflection instead of zooming in to hide them.
    Same seed, same remix."""
    rng = np.random.default_rng(seed)
    h, w = wall.shape[:2]
    img = wall[:, ::-1] if rng.random() < change else wall
    zoom = 1.0 / math.exp(rng.uniform(math.log(1 + 0.5 * change), math.log(1 + 2.0 * change)))  # always outward
    sh, sw = max(8, int(h * zoom)), max(8, int(w * zoom))
    small = cv2.resize(np.ascontiguousarray(img), (sw, sh), interpolation=cv2.INTER_AREA)
    oy, ox = int(rng.integers(0, sh)), int(rng.integers(0, sw))
    tiled = np.pad(small, ((oy, h), (ox, w), (0, 0)), mode="symmetric")
    img = np.ascontiguousarray(tiled[:h, :w])
    angle = float(rng.uniform(-1, 1)) * 15.0 * change
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    if change > 0.6:
        left = img[:, :w - w // 2]
        img = np.concatenate([left, img[:, :w // 2][:, ::-1]], axis=1)
    return np.clip(img, 0.0, 1.0).astype(np.float32)


class Graded:
    """Display-only colour grade of a part toward the reference stats. The correction is fixed by the part's start
    and end walls and eased between them, so it is continuous across joins and never fights the hue/saturation
    effects frame by frame. The chain itself (end_wall) stays ungraded."""

    def __init__(self, part, ref, start_wall, end_wall, strength, ease=True):
        self.part, self.ref, self.strength, self.ease = part, ref, strength, ease
        self.frames = part.frames
        self.src_start, self.src_end = wall_stats(start_wall), wall_stats(end_wall)

    def frame(self, index):
        u = smoothstep(index / self.frames) if self.ease else 0.0
        src = (1 - u) * self.src_start + u * self.src_end
        return match_stats(self.part.frame(index), src, self.ref, self.strength)

    def release(self):
        if hasattr(self.part, "release"):
            self.part.release()

    def end_wall(self):
        return self.part.end_wall()


class Timeline:
    """Background parts played back to back."""

    def __init__(self, parts):
        self.parts = parts
        self.starts = np.cumsum([0] + [p.frames for p in parts])
        self.total = int(self.starts[-1])
        self.current = None

    def frame(self, index):
        if not 0 <= index < self.total:
            raise IndexError(index)
        k = int(np.searchsorted(self.starts, index, side="right")) - 1
        if k != self.current:
            # Rendering moves forward through the parts: free the frames of the one we just left.
            if self.current is not None and hasattr(self.parts[self.current], "release"):
                self.parts[self.current].release()
            self.current = k
        return self.parts[k].frame(index - int(self.starts[k]))


def transition_length(seconds, fps):
    """Wan length (4k+1) that covers the transition plus the frame the next segment starts on."""
    n = int(round(seconds * fps))
    return 4 * math.ceil(n / 4) + 1
