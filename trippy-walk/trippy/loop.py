"""Turn a short generated clip into a seamless loop, and stretch a loop so it tiles the output length exactly."""
import cv2
import numpy as np


def loop_features(frames, masks=None, size=48):
    """Small per-frame feature vectors for comparing poses. Masked so only the subject counts."""
    feats = []
    for i, frame in enumerate(frames):
        f = cv2.resize(frame.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
        if masks is not None:
            m = cv2.resize(masks[i].astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
            f = np.concatenate([(f * m[..., None]).ravel(), m.ravel() * 2.0])
        feats.append(f.ravel())
    return np.stack(feats)


def find_loop(feats, min_gap, window=0):
    """Return (i, j), j - i >= min_gap, where frames around i best match frames around j. The loop is frames i..j-1.

    Frames i+k and j+k are compared for k in [-window, window), the span make_loop blends, so the
    crossfade mixes matching poses instead of double-exposing two different ones. One side of the
    seam must have `window` frames to blend with.
    """
    n = len(feats)
    if n <= min_gap:
        raise ValueError(f"clip has {n} frames, need more than min_cycle_frames={min_gap}")
    best = (np.inf, 0, n - 1)
    for i in range(n - min_gap):
        for j in range(i + min_gap, n):
            if window and i < window and j + window > n:
                continue
            ks = np.arange(max(-window, -i), min(window, n - j)) if window else np.array([0])
            d = np.abs(feats[i + ks] - feats[j + ks]).mean()
            if d < best[0]:
                best = (d, i, j)
    return best[1], best[2]


def make_loop(clip, i, j, crossfade):
    """Cut clip[i:j] and crossfade the seam using the frames just outside the loop. clip: float array (N, ...)."""
    n = len(clip)
    seq = clip[i:j].astype(np.float32).copy()
    length = len(seq)
    c = min(crossfade, length // 2)
    if c and i >= c:
        for k in range(c):
            a = (k + 1) / (c + 1)
            seq[length - c + k] = (1 - a) * clip[j - c + k] + a * clip[i - c + k]
    elif c and j + c <= n:
        for k in range(c):
            a = (k + 1) / (c + 1)
            seq[k] = a * clip[i + k] + (1 - a) * clip[j + k]
    return seq


def pingpong(clip):
    """Forward then backward. Always seamless, so it suits content that drifts away and never comes back."""
    return np.concatenate([clip, clip[-2:0:-1]]).astype(np.float32)


def fit_loop(seq, total_frames, blend=False):
    """Time-stretch a cyclic sequence to a length that divides total_frames, so the full video loops cleanly.

    blend=False repeats or drops the nearest frame: right for limbs, where blending neighbours double-exposes them.
    blend=True interpolates: smoother for slow, flowing content like a morphing background.
    """
    length = len(seq)
    divisors = [d for d in range(1, total_frames + 1) if total_frames % d == 0]
    new_len = min(divisors, key=lambda d: abs(d - length))
    out = []
    for f in range(new_len):
        pos = f * length / new_len
        a = int(pos)
        w = pos - a
        if blend:
            out.append((1 - w) * seq[a] + w * seq[(a + 1) % length])
        else:
            out.append(seq[int(round(pos)) % length])
    return np.stack(out)
