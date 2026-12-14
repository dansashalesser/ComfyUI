"""trippy run shots/<shot>.yaml — render a layered video, re-running only the stages whose inputs changed."""
import argparse
import copy
import time
from pathlib import Path

import yaml

from . import background as bg_mod
from . import composite, prep as prep_mod, subject as subject_mod
from .cache import file_hash, is_fresh, make_key, mark_fresh
from .comfy_client import Comfy
from .ground import Ground

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / "workflows"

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

    ai_frames = None
    if cfg["background"]["mode"] == "ai":
        gen = cfg["subject"]["gen"]
        ai_key = make_key(prep_key, {k: v for k, v in cfg["background"]["ai"].items() if k != "loop"}, cfg["ground"]["top"],
                          [gen["steps"], gen["cfg"], gen["shift"], gen["sampler"]], wf_hash("i2v.api.json"))
        d, fresh = stage("bg_ai", run_dir, ai_key, forced)
        if not fresh:
            bg_mod.run_ai(cfg, get_comfy(), prep, d)
        mark_fresh(d, ai_key)
        ai_frames = bg_mod.build_ai(cfg, d)
    elif cfg["background"]["mode"] != "procedural":
        raise SystemExit(f"background.mode must be 'procedural' or 'ai', got {cfg['background']['mode']!r}")

    print("[composite] rendering", flush=True)
    t0 = time.monotonic()
    h, w = prep["image"].shape[:2]
    gtop = int(cfg["ground"]["top"] * h)
    total = int(round(out["fps"] * out["seconds"]))
    background = bg_mod.Background(cfg, prep["plate"], gtop, total, ai_frames)
    ground = Ground(prep["plate"], gtop, prep["bbox"], cfg["ground"]["speed"], out["seconds"])
    print(f"  [ground] tile {ground.tile_w}px (repeat {ground.period or 'none'}), speed {ground.speed:.1f}px/s", flush=True)
    final = run_dir / "final.mp4"
    frames = composite.render(cfg, prep, subject, background, ground, final, run_dir / "alpha.mp4" if args.alpha else None)
    print(f"  [composite] {frames} frames in {time.monotonic() - t0:.0f}s", flush=True)
    print(f"\nDone in {time.monotonic() - started:.0f}s -> {final}")


def main():
    ap = argparse.ArgumentParser(prog="trippy", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="render a shot")
    r.add_argument("shot", help="path to a shot YAML, e.g. shots/dog_trip.yaml")
    r.add_argument("--force", default="", help="comma-separated stages to redo even if cached: prep,subject,bg_ai")
    r.add_argument("--comfy", default="http://127.0.0.1:8188", help="ComfyUI server URL")
    r.add_argument("--alpha", action="store_true", help="also write runs/<shot>/alpha.mp4 (subject matte)")
    args = ap.parse_args()
    if args.cmd == "run":
        cmd_run(args)


if __name__ == "__main__":
    main()
