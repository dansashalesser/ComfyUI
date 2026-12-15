"""trippy run shots/<shot>.yaml — render a layered video, re-running only the stages whose inputs changed."""
import argparse
import copy
import hashlib
import json
import queue
import random
import threading
import time
from pathlib import Path

import cv2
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
        "styles": {},  # named effect lists, picked per segment with `style:` or by random_sequence
        "grade": {"strength": 0.0},  # sequences: pull each part's brightness/colour back toward the input (0 = off)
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

    sequence = cfg.get("sequence")
    if not sequence and cfg.get("random_sequence"):
        sequence = cfg["sequence"] = random_sequence(cfg["random_sequence"])
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "sequence.yaml").write_text(yaml.safe_dump(sequence, sort_keys=False, width=120))
    if sequence:
        print_plan(sequence)
    if args.dry_run:
        return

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

    if sequence and not args.alpha:
        print("[composite] streaming: each part is composited while the next one generates", flush=True)
        stream_sequence(cfg, prep, subject, canvas, plate_wall, gtop, run_dir, forced, get_comfy, started)
        return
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


def random_sequence(rcfg):
    """Expand `random_sequence:` into segment/transition items: segments of random length and style, transitions
    with prompts dealt from the pool (no repeat until all are used) and random seeds. Same seed, same sequence."""
    rng = random.Random(rcfg.get("seed", 0))
    total = float(rcfg["total_seconds"])
    lo, hi = (float(x) for x in rcfg.get("segment_seconds", [5, 15]))
    step = float(rcfg.get("step", 0.5))
    styles = list(rcfg.get("styles") or [None])
    prompts = list(rcfg.get("prompts") or [TRANSITION_DEFAULTS["prompt"]])
    tbase = rcfg.get("transition") or {}
    tsec = float(merge(TRANSITION_DEFAULTS, tbase)["seconds"])
    seq, deck, remaining = [], [], total

    def segment(seconds):
        item = {"seconds": round(seconds, 3)}
        style = rng.choice(styles)
        if style is not None:
            item["style"] = style
        seq.append({"segment": item})

    while True:
        upper = min(hi, remaining - tsec - lo)  # leave room for a transition and at least one more short segment
        if remaining <= hi or upper < lo:
            segment(remaining)
            return seq
        segment(lo + step * rng.randint(0, int((upper - lo) / step)))
        remaining -= seq[-1]["segment"]["seconds"] + tsec
        if not deck:
            deck = prompts[:]
            rng.shuffle(deck)
        item = {**tbase, "prompt": deck.pop(), "seed": rng.randint(1, 2**31 - 1)}
        if isinstance(tbase.get("change"), (list, tuple)):  # a [min, max] range: draw how much this one redraws
            item["change"] = round(rng.uniform(*tbase["change"]), 2)
        seq.append({"transition": item})


def print_plan(sequence):
    t = 0.0
    for n, item in enumerate(sequence, start=1):
        (kind, opts), = item.items()
        opts = opts or {}
        seconds = float(opts.get("seconds", TRANSITION_DEFAULTS["seconds"] if kind == "transition" else 0))
        what = opts.get("style", "custom effects" if "effects" in opts else "default effects") if kind == "segment" \
            else (f"AI, seed {opts.get('seed', TRANSITION_DEFAULTS['seed'])}, change {opts.get('change', 0)}: "
                  f"{opts.get('prompt', 'default prompt')[:50]}...")
        print(f"  [plan] {n:2d}. {t:6.1f}s  {kind:<10} {seconds:5.1f}s  {what}", flush=True)
        t += seconds
    print(f"  [plan] total {t:.1f}s, {sum('transition' in i for i in sequence)} AI transitions", flush=True)


def segment_effects(cfg, opts):
    if "effects" in opts:
        return opts["effects"]
    if "style" in opts:
        styles = cfg["background"]["styles"]
        if opts["style"] not in styles:
            raise SystemExit(f"segment style {opts['style']!r} not in background.styles ({', '.join(styles) or 'none'})")
        return styles[opts["style"]]
    return cfg["background"]["effects"]


def morph_transition(cfg, canvas, wall, source, origin, tcfg, count, forced, get_comfy):
    """`mode: morph` transition: Wan image-to-image redraws the wall (`change` = denoise, how much is redrawn), then
    a procedural melt carries the old wall into the new one. ~1 min of AI instead of ~13 for a video transition."""
    denoise = float(tcfg.pop("change", 0.5))
    shift = float(tcfg.pop("img_shift", 3.0))
    warp = float(tcfg.pop("warp", 14.0))
    tcfg.pop("keep_detail", None)  # video-mode remix option; nothing to remix here
    # anchor 0..1: blend this much of the original mural into the start image, so its fine detail keeps coming back
    # and a long chain can't drift toward ever bigger, simpler creatures. 0 (default) keeps the old cache keys.
    anchor = float(tcfg.pop("anchor", 0.0))
    if anchor > 0:
        o = cv2.resize(bg_mod.as_float(origin), (source.shape[1], source.shape[0]), interpolation=cv2.INTER_AREA)
        source = (1.0 - anchor) * source + anchor * o
    start = (np.clip(source, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    gen = cfg["subject"]["gen"]
    key = make_key("morph", hashlib.sha256(start.tobytes()).hexdigest(), tcfg, denoise, shift,
                   [gen["steps"], gen["cfg"], gen["sampler"]], wf_hash("img2img.api.json"))
    d = ROOT / "runs" / "_transitions" / key
    d.mkdir(parents=True, exist_ok=True)
    label = f"transition_{count}"
    fresh = is_fresh(d, key) and label not in forced and "transitions" not in forced
    print(f"[{label}] {'cached' if fresh else 'running'} ({key}, morph, change {denoise})", flush=True)
    if not fresh:
        bg_mod.generate_still(get_comfy(), start, tcfg, gen, denoise, shift, f"AI redraw {count}", d)
    mark_fresh(d, key)
    new_wall = np.load(d / "gen.npz")["frames"][0]  # kept as uint8: exact, and 4x smaller over a long chain
    return bg_mod.Morph(canvas, wall, new_wall, tcfg["seconds"], cfg["output"]["fps"], warp=warp), key


def build_sequence(cfg, canvas, wall, run_dir, forced, get_comfy):
    return bg_mod.Timeline([part for part, _ in iter_sequence(cfg, canvas, wall, run_dir, forced, get_comfy)])


def iter_sequence(cfg, canvas, wall, run_dir, forced, get_comfy):
    """Chain segments and AI transitions, yielding (part, cache key or "") one at a time, in order. Each part starts
    on the wall the previous one ended on.

    Transitions are cached by content in runs/_transitions/<key>, shared by all shots: the same start image, prompt
    and seed are never generated twice, whatever the segment timing around them.
    """
    fps = cfg["output"]["fps"]
    count = 0
    ref = bg_mod.wall_stats(wall)  # the input mural's look: what grading and normalisation aim for
    origin = wall  # the input mural itself: what morph `anchor` pulls each redraw back toward
    grade = float(cfg["background"]["grade"]["strength"])
    for n, item in enumerate(cfg["sequence"], start=1):
        (kind, opts), = item.items()
        opts = opts or {}
        tag = ""
        if kind == "segment":
            part = bg_mod.Segment(canvas, wall, segment_effects(cfg, opts), opts.get("seconds", cfg["output"]["seconds"]), fps)
        elif kind == "transition":
            count += 1
            tcfg = merge(TRANSITION_DEFAULTS, opts)
            # normalize: feed Wan a start image pulled back to the input's brightness/colour, so the slight darkening
            # of each AI pass doesn't compound over a long chain. Not part of the key itself: the start image is.
            source = bg_mod.normalize_wall(wall, ref) if tcfg.pop("normalize", False) else bg_mod.as_float(wall)
            if tcfg.pop("mode", "video") == "morph":
                part, tag = morph_transition(cfg, canvas, wall, source, origin, tcfg, count, forced, get_comfy)
                print(f"  [sequence] {n}. {kind} {part.frames / fps:.1f}s", flush=True)
                end = part.end_wall()
                yield (bg_mod.Graded(part, ref, wall, end, grade) if grade > 0 else part), tag
                wall = end
                continue
            # change 0..1: scramble the start image's layout so Wan redraws the composition instead of re-animating it
            change = float(tcfg.pop("change", 0.0))
            # keep_detail: zoom out and mirror-tile rather than zoom in, so later scenes stay dense
            source = bg_mod.remix(source, change, tcfg["seed"], keep_detail=tcfg.pop("keep_detail", False))
            start = (np.clip(source, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
            length = bg_mod.transition_length(tcfg["seconds"], fps)
            key = make_key(hashlib.sha256(start.tobytes()).hexdigest(), tcfg, length, gen_params(cfg), wf_hash("i2v.api.json"))
            d = ROOT / "runs" / "_transitions" / key
            d.mkdir(parents=True, exist_ok=True)
            label = f"transition_{count}"
            fresh = is_fresh(d, key) and label not in forced and "transitions" not in forced
            print(f"[{label}] {'cached' if fresh else 'running'} ({key})", flush=True)
            if not fresh:
                bg_mod.generate(get_comfy(), start, tcfg, cfg["subject"]["gen"], length, f"AI transition {count}", d)
            mark_fresh(d, key)
            tag = key
            part = bg_mod.Transition(canvas, wall, np.load(d / "gen.npz")["frames"], tcfg["seconds"], fps,
                                     dissolve=0.5 + change)  # a scrambled start needs a longer cross-fade in
        else:
            raise SystemExit(f"sequence items must be 'segment' or 'transition', got {kind!r}")
        print(f"  [sequence] {n}. {kind} {part.frames / fps:.1f}s", flush=True)
        end = part.end_wall()
        yield (bg_mod.Graded(part, ref, wall, end, grade, ease=kind == "transition") if grade > 0 else part), tag
        wall = end


def sequence_frames(cfg):
    """Total frames of a sequence, from the plan alone (before anything is generated)."""
    fps = cfg["output"]["fps"]
    total = 0
    for item in cfg["sequence"]:
        (kind, opts), = item.items()
        opts = opts or {}
        default = TRANSITION_DEFAULTS["seconds"] if kind == "transition" else cfg["output"]["seconds"]
        total += int(round(float(opts.get("seconds", default)) * fps))
    return total


def stream_sequence(cfg, prep, subject, canvas, wall, gtop, run_dir, forced, get_comfy, started):
    """Render a sequence as it is generated: a worker thread composites each part into its own chunk file while the
    main thread waits on the next AI redraw, so compositing costs almost no extra time. Every `preview_every` parts
    the chunks are joined into so_far.mp4 (a stream copy), a video that grows as the run goes. Chunks are named by
    a hash of everything that shaped them, so a restarted run skips the ones already written."""
    out = cfg["output"]
    fps = out["fps"]
    total = sequence_frames(cfg)
    ground = Ground(prep["plate"], gtop, prep["bbox"], cfg["ground"]["speed"], total / fps)
    print(f"  [ground] tile {ground.tile_w}px (repeat {ground.period or 'none'}), speed {ground.speed:.1f}px/s", flush=True)
    comp = composite.Compositor(cfg, prep, subject, gtop, ground, total, loop_whole=False)
    chunk_dir = run_dir / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    every = int(out.get("preview_every", 10))
    chain = hashlib.sha256(json.dumps({k: v for k, v in cfg.items() if k not in ("sequence", "random_sequence")},
                                      sort_keys=True, default=str).encode())
    # Unbounded on purpose: a queued part holds only its small walls (frames are built when it is composited), so
    # a resumed run can race through its cached redraws and start new AI work while the backlog composites.
    jobs = queue.Queue()
    state = {"done": [], "error": None, "reused": 0}

    def worker():
        while (job := jobs.get()) is not None:
            if state["error"]:
                continue  # keep draining so the main thread never blocks on a full queue
            part, f0, path = job
            try:
                if path.exists():
                    state["reused"] += 1
                else:
                    composite.render_chunk(comp, part, f0, path)
                state["done"].append(path)
                if len(state["done"]) % every == 0:
                    composite.concat_chunks(state["done"], run_dir / "so_far.mp4")
                    print(f"  [so far] {(f0 + part.frames) / fps / 60:.1f} min of video -> {run_dir / 'so_far.mp4'}", flush=True)
            except Exception as e:  # surfaced on the main thread
                state["error"] = e

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    f0 = 0
    try:
        parts = iter_sequence(cfg, canvas, wall, run_dir, forced, get_comfy)
        for n, (item, (part, tag)) in enumerate(zip(cfg["sequence"], parts), start=1):
            if state["error"]:
                break
            chain.update(json.dumps([item, tag, f0], sort_keys=True, default=str).encode())
            jobs.put((part, f0, chunk_dir / f"{n:05d}_{chain.hexdigest()[:12]}.mp4"))
            f0 += part.frames
    finally:
        jobs.put(None)
        thread.join()
    if state["error"]:
        raise state["error"]
    final = run_dir / "final.mp4"
    composite.concat_chunks(state["done"], final)
    composite.concat_chunks(state["done"], run_dir / "so_far.mp4")
    print(f"  [composite] {f0} frames ({f0 / fps:.1f}s) in {len(state['done'])} chunks ({state['reused']} reused)", flush=True)
    print(f"\nDone in {time.monotonic() - started:.0f}s -> {final}")


def main():
    ap = argparse.ArgumentParser(prog="trippy", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="render a shot")
    r.add_argument("shot", help="path to a shot YAML, e.g. shots/dog_trip.yaml")
    r.add_argument("--force", default="", help="comma-separated stages to redo even if cached: prep,subject,bg_ai,transition_<n> (n-th transition),transitions")
    r.add_argument("--dry-run", action="store_true", help="print the sequence plan and stop (no ComfyUI, no rendering)")
    r.add_argument("--comfy", default="http://127.0.0.1:8188", help="ComfyUI server URL")
    r.add_argument("--alpha", action="store_true", help="also write runs/<shot>/alpha.mp4 (subject matte)")
    args = ap.parse_args()
    if args.cmd == "run":
        cmd_run(args)


if __name__ == "__main__":
    main()
