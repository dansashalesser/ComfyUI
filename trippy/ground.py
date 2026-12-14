"""Treadmill ground: cut a clean strip of the ground band, make it tile seamlessly, scroll it."""
import numpy as np


def detect_period(strip, min_lag=40):
    """Dominant horizontal repeat (e.g. sidewalk slab joints) in pixels, or None."""
    profile = strip.mean(axis=(0, 2))
    profile = profile - profile.mean()
    n = len(profile)
    if n < 2 * min_lag or not profile.any():
        return None
    ac = np.correlate(profile, profile, mode="full")[n - 1:]
    ac = ac / ac[0]
    lags = np.arange(min_lag, n // 2)
    best = lags[int(np.argmax(ac[lags]))]
    return int(best) if ac[best] > 0.3 else None


class Ground:
    def __init__(self, plate, top, subject_bbox, speed, seconds, blend=16, margin=40):
        band = plate[top:].astype(np.float32) / 255.0
        width = band.shape[1]
        x0, x1 = subject_bbox[0] - margin, subject_bbox[2] + margin
        a, b = max([(0, max(0, x0)), (min(width, x1), width)], key=lambda s: s[1] - s[0])
        clean = band[:, a:b]
        usable = clean.shape[1] - blend
        if usable < 64:
            raise RuntimeError("not enough clean ground beside the subject to build a treadmill tile")

        period = detect_period(clean[:, :usable])
        tile_w = usable // period * period if period else usable
        tile = clean[:, :tile_w].copy()
        ramp = np.linspace(0.0, 1.0, blend, dtype=np.float32)[None, :, None]
        tile[:, :blend] = clean[:, tile_w:tile_w + blend] * (1 - ramp) + clean[:, :blend] * ramp

        self.tile = tile
        self.width = width
        self.tile_w = tile_w
        laps = max(1, round(speed * seconds / tile_w))
        self.speed = laps * tile_w / seconds  # snapped so the last frame lines up with the first
        self.period = period

    def frame(self, t):
        shift = self.speed * t
        pos = (np.arange(self.width) + shift) % self.tile_w
        i0 = np.floor(pos).astype(int)
        w = (pos - i0).astype(np.float32)[None, :, None]
        return self.tile[:, i0] * (1 - w) + self.tile[:, (i0 + 1) % self.tile_w] * w
