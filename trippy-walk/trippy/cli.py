"""trippy run shots/<shot>.yaml — render a layered video, re-running only the stages whose inputs changed."""
import argparse
import copy
import hashlib
import time
from pathlib import Path

import numpy as np
import yaml

from . import background as bg_mod
from . import composite, prep as prep_mod, subject as subject_mod
from .cache import file_hash, is_fresh, make_key, mark_fresh
from .comfy_client import Comfy
from .ground import Ground

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / "workflows"

TRANSITION_DEFAULTS = {
    "seconds": 3,
    "prompt": "the psychedelic mural comes alive and grows even more intricate: eyes blink open, grinning mouths, ears "
              "sprout from the patterns, fantastical creatures emerge, bold black outlines, saturated neon colors, "
              "highly detailed cartoon illustration, static camera",
    "negative": "blurry, smooth gradients, abstract color blobs, melting liquid paint, washed out, low detail, "
                "camera movement, text, people",
    "size": 640,
    "seed": 11,
}

DEFAULTS = {
    "output": {"seconds": 10, "fps": 24, "width": 1512, "height": 704},
    "subject": {
        "mask_prompt": "dog",
        "mask_threshold": 0.5,
        "prompt": "",
        "negative": "camera movement, blurry, static, extra legs, deformed",
        "crop_pad": 1.4,
        "gen": {"size": 640, "frames": 49, "steps": 20, "cfg": 5.0, "shift": 8.0, "sampler": "uni_pc", "seed": 42},
        "loop": {"min_cycle_frames": 16, "crossfade": 6},
    },
    "ground": {"top": 0.70, "speed": 140},
    "background": {
        "mode": "procedural",
        "ai": {
            "prompt": "psychedelic mural, colors flowing and melting, patterns breathing and morphing, static camera",
            "negative": "camera movement, blurry, text, people",
            "size": 640,
            "frames": 49,
            "seed": 7,
            "loop": {"mode": "pingpong", "min_cycle_frames": 16, "crossfade": 8},  # mode: pingpong | cut
        },
        "effects": [],
    },
    "composite": {"shadow_strength": 0.35, "shadow_blur": 31, "matte_erode": 1, "matte_feather": 1.2},
}


def merge(base, override):
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def wf_hash(*names):
    return [file_hash(WORKFLOWS / n) for n in names]


def stage(name, run_dir, key, forced):
    d = run_dir / name
    d.mkdir(parents=True, exist_ok=True)
    fresh = is_fresh(d, key) and name not in forced
    print(f"[{name}] {'cached' if fresh else 'running'}", flush=True)
    return d, fresh


def cmd_run(args):
    shot = Path(args.shot).resolve()
    cfg = merge(DEFAULTS, yaml.safe_load(shot.read_text()))
    forced = {s.strip() for s in args.force.split(",") if s.strip()}
    run_dir = ROOT / "runs" / shot.stem
    out = cfg["output"]
    started = time.monotonic()

    comfy = None

    def get_comfy():
        nonlocal comfy
        comfy = comfy or Comfy(args.comfy)
        return comfy

    input_path = (ROOT / cfg["input"]).resolve()
    image = prep_mod.load_input(input_path, out["width"], out["height"])

    prep_key = make_key(file_hash(input_path), out["width"], out["height"],
                        cfg["subject"]["mask_prompt"], cfg["subject"]["mask_threshold"], cfg["ground"]["top"],
                        wf_hash("still_mask.api.json"))
    d, fresh = stage("prep", run_dir, prep_key, forced)
    prep = prep_mod.load(d) if fresh else prep_mod.run(cfg, get_comfy(), image, d)
    mark_fresh(d, prep_key)

    subject_key = make_key(prep_key, {k: v for k, v in cfg["subject"].items() if k != "loop"}, wf_hash("subject.api.json"))
    d, fresh = stage("subject", run_dir, subject_key, forced)
    if not fresh:
        subject_mod.run(cfg, get_comfy(), prep, d)
    mark_fresh(d, subject_key)
    subject = subject_mod.build(cfg, d)

    h, w = prep["image"].shape[:2]
    gtop = int(cfg["ground"]["top"] * h)
    canvas = bg_mod.Canvas(h, w, gtop)
    plate_wall = prep["plate"][:gtop].astype(np.float32) / 255.0
    sequence = cfg.get("sequence")

    if sequence:
        timeline = build_sequence(cfg, canvas, plate_wall, run_dir, forced, get_comfy)
    else:
        ai_frames = None
        if cfg["background"]["mode"] == "ai":
            ai_key = make_key(prep_key, {k: v for k, v in cfg["background"]["ai"].items() if k != "loop"}, cfg["ground"]["top"],
                              gen_params(cfg), wf_hash("i2v.api.json"))
            d, fresh = stage("bg_ai", run_dir, ai_key, forced)
            if not fresh:
                bg_mod.run_ai(cfg, get_comfy(), prep, d)
            mark_fresh(d, ai_key)
            ai_frames = bg_mod.build_ai(cfg, d)
        elif cfg["background"]["mode"] != "procedural":
            raise SystemExit(f"background.mode must be 'procedural' or 'ai', got {cfg['background']['mode']!r}")
        timeline = bg_mod.Timeline([bg_mod.Segment(canvas, plate_wall, cfg["background"]["effects"], out["seconds"], out["fps"], ai_frames)])

    print("[composite] rendering", flush=True)
    t0 = time.monotonic()
    ground = Ground(prep["plate"], gtop, prep["bbox"], cfg["ground"]["speed"], timeline.total / out["fps"])
    print(f"  [ground] tile {ground.tile_w}px (repeat {ground.period or 'none'}), speed {ground.speed:.1f}px/s", flush=True)
    final = run_dir / "final.mp4"
    frames = composite.render(cfg, prep, subject, timeline, gtop, ground, final,
                              run_dir / "alpha.mp4" if args.alpha else None, loop_whole=not sequence)
    print(f"  [composite] {frames} frames ({frames / out['fps']:.1f}s) in {time.monotonic() - t0:.0f}s", flush=True)
    print(f"\nDone in {time.monotonic() - started:.0f}s -> {final}")


def gen_params(cfg):
    """The Wan sampler settings shared by every background generation."""
    gen = cfg["subject"]["gen"]
    return [gen["steps"], gen["cfg"], gen["shift"], gen["sampler"]]


def build_sequence(cfg, canvas, wall, run_dir, forced, get_comfy):
    """Chain segments and AI transitions. Each part starts on the wall the previous one ended on."""
    fps = cfg["output"]["fps"]
    parts = []
    for n, item in enumerate(cfg["sequence"], start=1):
        (kind, opts), = item.items()
        opts = opts or {}
        if kind == "segment":
            part = bg_mod.Segment(canvas, wall, opts.get("effects", cfg["background"]["effects"]),
                                  opts.get("seconds", cfg["output"]["seconds"]), fps)
        elif kind == "transition":
            tcfg = merge(TRANSITION_DEFAULTS, opts)
            start = (np.clip(wall, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
            length = bg_mod.transition_length(tcfg["seconds"], fps)
            key = make_key(hashlib.sha256(start.tobytes()).hexdigest(), tcfg, length, gen_params(cfg), wf_hash("i2v.api.json"))
            d, fresh = stage(f"transition_{n}", run_dir, key, forced)
            if not fresh:
                bg_mod.generate(get_comfy(), start, tcfg, cfg["subject"]["gen"], length, f"AI transition {n}", d)
            mark_fresh(d, key)
            ai = np.load(d / "gen.npz")["frames"].astype(np.float32) / 255.0
            part = bg_mod.Transition(canvas, wall, ai, tcfg["seconds"], fps)
        else:
            raise SystemExit(f"sequence items must be 'segment' or 'transition', got {kind!r}")
        print(f"  [sequence] {n}. {kind} {part.frames / fps:.1f}s", flush=True)
        parts.append(part)
        wall = part.end_wall()
    return bg_mod.Timeline(parts)


def main():
    ap = argparse.ArgumentParser(prog="trippy", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="render a shot")
    r.add_argument("shot", help="path to a shot YAML, e.g. shots/dog_trip.yaml")
    r.add_argument("--force", default="", help="comma-separated stages to redo even if cached: prep,subject,bg_ai,transition_<n>")
    r.add_argument("--comfy", default="http://127.0.0.1:8188", help="ComfyUI server URL")
    r.add_argument("--alpha", action="store_true", help="also write runs/<shot>/alpha.mp4 (subject matte)")
    args = ap.parse_args()
    if args.cmd == "run":
        cmd_run(args)


if __name__ == "__main__":
    main()
