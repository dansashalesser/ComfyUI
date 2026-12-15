"""Offline checks for the procedural layers and loop maths (no ComfyUI needed)."""
import numpy as np

from trippy.background import Graded, remix, match_stats, wall_stats, Canvas, Segment, Timeline, Transition, snap_period, transition_length
from trippy.ground import Ground
from trippy.loop import find_loop, fit_loop, loop_features, make_loop, pingpong


def synthetic_plate(h=200, w=600, top=140):
    rng = np.random.default_rng(0)
    plate = (rng.random((h, w, 3)) * 255).astype(np.uint8)
    for x in range(0, w, 50):  # slab joints every 50 px in the ground band
        plate[top:, x:x + 2] = 20
    return plate


def test_snap_period_divides_clip():
    assert snap_period(3.0, 10) == 10 / 3
    assert snap_period(25.0, 10) == 10


ALL_EFFECTS = [{"liquid_warp": {"period": 1.7}}, {"swirl": {"period": 3}}, {"hue_cycle": {"period": 4}},
               {"breathe_zoom": {"period": 1}}, {"saturation_pulse": {"period": 2}}]


def wall_and_canvas():
    plate = synthetic_plate()
    return Canvas(200, 600, 140), plate[:140].astype(np.float32) / 255.0


def test_segment_starts_and_ends_on_its_base():
    canvas, wall = wall_and_canvas()
    seg = Segment(canvas, wall, ALL_EFFECTS, seconds=4, fps=24)
    assert np.abs(seg.frame(0)[:140] - wall).max() < 1e-3          # identity at the start...
    assert np.abs(seg.end_wall() - wall).max() < 1e-3               # ...and after the last frame
    assert np.abs(seg.frame(30)[:140] - wall).max() > 0.05          # but clearly moving in between


def test_chain_has_no_jump_at_the_joins():
    canvas, wall = wall_and_canvas()
    seg_a = Segment(canvas, wall, ALL_EFFECTS, seconds=2, fps=24)
    n = transition_length(1, 24)
    ai = np.stack([np.clip(wall * (1 + 0.02 * k), 0, 1) * 255 + 0.5 for k in range(n)]).astype(np.uint8)  # fake AI drift
    trans = Transition(canvas, seg_a.end_wall(), ai, seconds=1, fps=24)
    seg_b = Segment(canvas, trans.end_wall(), ALL_EFFECTS, seconds=2, fps=24)
    tl = Timeline([seg_a, trans, seg_b])
    assert tl.total == 48 + 24 + 48
    assert np.abs(tl.frame(48) - seg_a.frame(48)).max() < 1e-3      # transition starts where A would continue
    assert np.abs(tl.frame(72) - trans.frame(24)).max() < 1e-3      # B starts where the transition ends


def test_ground_tile_and_loop():
    g = Ground(synthetic_plate(), 140, subject_bbox=[250, 50, 350, 150], speed=120, seconds=4)
    assert g.period == 50 and g.tile_w % 50 == 0
    assert np.abs(g.frame(0.0) - g.frame(4.0)).max() < 1e-5


def test_find_and_make_loop():
    n, period = 40, 12
    t = np.arange(n)
    frames = np.stack([np.full((8, 8, 3), 0.5 + 0.4 * np.sin(2 * np.pi * k / period)) for k in t]).astype(np.float32)
    i, j = find_loop(loop_features(frames), min_gap=10)
    assert (j - i) % period == 0
    seq = make_loop(frames, i, j, crossfade=4)
    assert len(seq) == j - i
    assert len(fit_loop(seq, 240)) in {d for d in range(1, 241) if 240 % d == 0}


def test_nearest_fit_never_blends_frames():
    seq = np.arange(47, dtype=np.float32)[:, None]
    out = fit_loop(seq, 240)
    assert len(out) == 48 and set(out.ravel()) <= set(seq.ravel())


def test_pingpong_is_seamless():
    clip = np.arange(5, dtype=np.float32)
    pp = pingpong(clip)
    assert list(pp) == [0, 1, 2, 3, 4, 3, 2, 1]  # next cycle restarts at 0, one step from the last frame


def test_random_sequence_fills_total_with_bounded_segments():
    from trippy.cli import random_sequence
    rcfg = {"seed": 3, "total_seconds": 120, "segment_seconds": [5, 15], "styles": ["hard", "soft"],
            "transition": {"seconds": 3}, "prompts": ["a", "b", "c"]}
    seq = random_sequence(rcfg)
    kinds = [next(iter(item)) for item in seq]
    assert kinds[0] == kinds[-1] == "segment" and all(a != b for a, b in zip(kinds, kinds[1:]))
    segs = [item["segment"] for item in seq if "segment" in item]
    assert all(5 <= s["seconds"] <= 15 and s["style"] in {"hard", "soft"} for s in segs)
    total = sum(s["seconds"] for s in segs) + 3 * (len(segs) - 1)
    assert abs(total - 120) < 1e-9
    assert seq == random_sequence(rcfg)                               # same seed, same video
    assert seq != random_sequence({**rcfg, "seed": 4})


def test_grade_brightens_dark_toward_reference_and_keeps_black():
    canvas, wall = wall_and_canvas()
    dark = wall * 0.35
    out = match_stats(dark, wall_stats(dark), wall_stats(wall))
    assert abs(wall_stats(out)[0] - wall_stats(wall)[0]) < abs(wall_stats(dark)[0] - wall_stats(wall)[0]) / 3
    assert match_stats(np.zeros_like(wall), wall_stats(dark), wall_stats(wall)).max() < 1e-3


def test_graded_chain_is_continuous_at_the_joins():
    canvas, wall = wall_and_canvas()
    ref = wall_stats(wall)
    seg_a = Segment(canvas, wall, ALL_EFFECTS, seconds=2, fps=24)
    n = transition_length(1, 24)
    ai = np.stack([np.clip(wall * (1 - 0.02 * k), 0, 1) * 255 + 0.5 for k in range(n)]).astype(np.uint8)  # darkening
    trans = Transition(canvas, seg_a.end_wall(), ai, seconds=1, fps=24)
    seg_b = Segment(canvas, trans.end_wall(), ALL_EFFECTS, seconds=2, fps=24)
    parts = [Graded(seg_a, ref, wall, seg_a.end_wall(), 1.0, ease=False),
             Graded(trans, ref, seg_a.end_wall(), trans.end_wall(), 1.0),
             Graded(seg_b, ref, trans.end_wall(), seg_b.end_wall(), 1.0, ease=False)]
    tl = Timeline(parts)
    assert np.abs(tl.frame(48) - parts[0].frame(48)).max() < 5e-3   # graded A would continue into graded transition
    assert np.abs(tl.frame(72) - parts[1].frame(24)).max() < 5e-3   # graded transition ends where graded B starts
    assert wall_stats(tl.frame(72)[:140])[0] > wall_stats(trans.end_wall())[0] + 3  # and B is brighter than raw


def test_remix_is_identity_at_zero_deterministic_and_grows_with_change():
    canvas, wall = wall_and_canvas()
    assert remix(wall, 0.0, seed=5) is wall
    assert np.array_equal(remix(wall, 0.5, seed=5), remix(wall, 0.5, seed=5))
    diffs = [np.abs(remix(wall, c, seed=5) - wall).mean() for c in (0.2, 0.9)]
    assert remix(wall, 0.9, seed=5).shape == wall.shape and diffs[0] > 0.01 and diffs[1] >= diffs[0] * 0.8


def test_random_sequence_draws_change_from_a_range():
    from trippy.cli import random_sequence
    rcfg = {"seed": 3, "total_seconds": 60, "segment_seconds": [5, 15], "transition": {"change": [0.2, 0.8]},
            "prompts": ["a", "b"]}
    changes = [item["transition"]["change"] for item in random_sequence(rcfg) if "transition" in item]
    assert changes and all(0.2 <= c <= 0.8 for c in changes)


def test_dense_remix_is_deterministic_and_leaves_old_remix_unchanged():
    canvas, wall = wall_and_canvas()
    assert remix(wall, 0.0, seed=5, keep_detail=True) is wall
    dense = remix(wall, 0.7, seed=5, keep_detail=True)
    assert dense.shape == wall.shape and np.array_equal(dense, remix(wall, 0.7, seed=5, keep_detail=True))
    assert np.array_equal(remix(wall, 0.7, seed=5), remix(wall, 0.7, seed=5, keep_detail=False))
    assert np.abs(dense - remix(wall, 0.7, seed=5)).mean() > 0.01


def test_morph_starts_and_ends_exactly_on_its_walls():
    from trippy.background import Morph
    canvas, wall = wall_and_canvas()
    new = np.clip(wall[::-1] * 0.8 + 0.1, 0, 1).astype(np.float32)
    m = Morph(canvas, wall, new, seconds=2, fps=24)
    assert m.frames == 48
    assert np.abs(m.frame(0)[:140] - wall).max() < 1e-5                # starts on the old wall
    assert np.abs(m.end_wall() - new).max() < 1e-5                     # the next part starts on the new one
    assert np.abs(m.frame(47)[:140] - new).mean() < 0.03               # last frame is already almost there
    mid = m.frame(24)[:140]
    assert np.abs(mid - (wall + new) / 2).mean() > 0.01                # and it melts (warps) in between


def test_uint8_wall_chain_is_seamless_and_frees_played_parts():
    from trippy.background import Morph, Segment, Timeline
    canvas, wall = wall_and_canvas()
    new = (np.clip(wall[::-1] * 0.8 + 0.1, 0, 1) * 255).astype(np.uint8)   # an AI wall, kept as uint8
    seg1 = Segment(canvas, wall, [], 1, 24)
    morph = Morph(canvas, seg1.end_wall(), new, 1, 24)
    seg2 = Segment(canvas, morph.end_wall(), [], 1, 24)
    tl = Timeline([seg1, morph, seg2])
    frames = [tl.frame(i) for i in range(tl.total)]
    assert seg1._static is None and morph.a is None                     # played parts were freed
    assert np.abs(frames[24] - frames[23]).mean() < 0.02                 # into the morph
    assert np.abs(seg2.frame(0) - morph.frame(24)).max() < 1e-5        # morph ends exactly where seg2 starts
    assert morph.end_wall().dtype == np.uint8                           # the chain carries the compact wall
