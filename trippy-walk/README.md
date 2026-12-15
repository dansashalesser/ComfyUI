# trippy-walk

Takes one image and makes a looping video out of **layers that each move differently**:

| Layer | How it moves | Cost |
|---|---|---|
| **Subject** (e.g. the dog) | AI: Wan 2.2 TI2V-5B animates a crop around it, SAM3 cuts it out, the clip is turned into a seamless loop | one ~2 s generation, cached |
| **Ground** (sidewalk band) | Procedural treadmill: a clean strip is made tileable and scrolled | seconds |
| **Background** (mural) | `procedural` effects stack, or `ai` (Wan animates the mural first) with effects on top | seconds / one generation |

Everything is local and free. It lives inside a ComfyUI fork; ComfyUI does the AI work over its local HTTP API.

## Setup on a new machine (Apple Silicon or NVIDIA, Python 3.12, `uv`, `ffmpeg`)

```bash
git clone -b trippy-walk https://github.com/dansashalesser/ComfyUI.git && cd ComfyUI
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python torch torchvision torchaudio -r requirements.txt
trippy-walk/scripts/download_models.sh          # ~20 GB, resumable
(cd trippy-walk && uv sync)
```

Keeping up with ComfyUI: `git remote add upstream https://github.com/Comfy-Org/ComfyUI.git`, then `git fetch upstream && git merge upstream/master`.

## Run

Commands below run from the ComfyUI checkout.

1. Start ComfyUI (leave it running):
   ```bash
   .venv/bin/python main.py --listen 127.0.0.1 --port 8188
   ```
2. Render a shot:
   ```bash
   cd trippy-walk && .venv/bin/python -m trippy.cli run shots/dog_trip.yaml
   ```
   Output: `runs/dog_trip/final.mp4`. Add `--alpha` for the subject matte (`alpha.mp4`).
   `runs/dog_trip/subject/loop_preview.mp4` shows the dog loop and its mask side by side.

## Tweaking

Edit `shots/dog_trip.yaml` (or copy it to a new shot). Only stages whose inputs changed re-run:

| You change | What re-runs |
|---|---|
| `background.effects`, `ground.*`, `subject.loop.*`, `output.seconds` | composite only (seconds) |
| `subject.prompt`, `subject.gen.*` (e.g. `seed`) | dog generation (minutes) + composite |
| `input`, `subject.mask_prompt` | everything |
| `background.mode: ai`, `background.ai.*` | AI background generation + composite |

`--force subject` (or `prep`, `bg_ai`) redoes a stage even if it's cached.

Timings on the M5 (32 GB): dog generation ~11 min (640×640, 49 frames, 20 steps at ~20 s/step), composite ~9 s.
Cache keys depend on content, not the shot name, so a new shot can reuse an old dog by copying `runs/<old>/prep` and `runs/<old>/subject` into `runs/<new>/` (that's how `dog_trip_ai.yaml` was seeded).

### Subject loop
The 49 generated frames are drift-locked (dog pinned in place) and cut into the cleanest walk cycle.
`loop.crossfade: 0` hard-cuts at the best-matching pose. Values above 0 blend the seam, but if the poses differ you get ghost legs.

### Sequences: diverse backgrounds with little AI time
Add a `sequence:` list to chain parts back to back (see `shots/dog_trip_chain.yaml`):

```yaml
sequence:
  - segment: { seconds: 10 }                          # procedural effects on the current mural
  - transition: { seconds: 3, prompt: "...", seed: 11 }  # Wan grows a new mural out of the last one
  - segment: { seconds: 10, effects: [...] }           # optional own effects list...
  - segment: { seconds: 8, style: soft }               # ...or a named list from background.styles
```

Every effect is the identity at the start and end of its period. So a segment begins exactly on its base image
and finishes back on it, the transition starts from that image, and the next segment starts on the transition's
last frame. No visible cuts. The dog and the treadmill run continuously across all parts. Only transitions cost
AI time (~13 min for 3 s). They are cached by content in `runs/_transitions/`, shared by all shots, so retiming
segments or changing their style never regenerates one. `--force transition_<n>` redoes the n-th transition.

**Random sequences** (see `shots/dog_trip_2min.yaml`): instead of listing parts, give `random_sequence:` with a
`seed`, `total_seconds`, `segment_seconds: [min, max]`, the `styles` to pick from (e.g. `hard` / `soft`, defined
under `background.styles`) and a pool of transition `prompts`. Segment lengths, styles, prompt order and AI seeds
are drawn from the seed; the expanded plan is printed and saved to `runs/<shot>/sequence.yaml`. Preview it with
`--dry-run`, which runs nothing. Rendering cost ≈ number of transitions × 13 min.

**Long chains get darker:** each Wan pass darkens a little and it compounds. Two fixes:
- `background.grade: { strength: 1.0 }`: render-only, free. Each part's brightness and colour is eased back toward
  the input mural. Can't recover detail already crushed to black.
- `transition: { normalize: true }` (plus "dark, black background" in the negative): Wan gets a start image pulled
  back to the input's look, so the darkening never compounds. Costs regenerating the transitions. See
  `shots/dog_trip_2min_bright.yaml`.

**How much each transition redraws:** Wan always keeps the start image's layout, so the same big face can carry
through many transitions. `transition: { change: 0.5 }` (0..1) scrambles the start image's layout before Wan sees
it: random mirror, zoom into a region, tilt, and above 0.6 a kaleidoscope fold. Wan then has to draw a new
composition, while the visible cross-fade still starts from the real previous frame. In `random_sequence` give a
range, e.g. `change: [0.3, 0.8]`, to draw it per transition. Free; 0 (the default) changes nothing.
Repeated zoom-ins drift toward big simple close-ups; `keep_detail: true` zooms out and mirror-tiles instead, but
repeated zoom-outs drift toward fine texture. Morph mode (below) avoids the problem altogether.

**Morph transitions (fast, recommended for tests):** `transition: { mode: morph, change: 0.5 }` swaps the 3 s of
AI video for one Wan **image-to-image** redraw of the whole wall (`workflows/img2img.api.json`, run at the wall's
full resolution). `change` is the denoise strength, i.e. how much gets redrawn: 0.45 keeps the mural recognisable
while it fills with creatures, 0.6 draws a new scene in the same style, 0.75 is mostly new. No zoom is needed, so
scale and density hold over a long chain, and brightness stays put. The 3 s in between are a procedural melt: a
cross-fade through a liquid warp that peaks mid-way. About 1 min of AI per transition instead of ~13, so a 30 s
test (`shots/dog_trip_30s_morph.yaml`) renders in about 4 min and a 2-minute video in roughly 10. `warp` (default
14 px) sets how strongly it melts. The default `mode: video` keeps the Wan image-to-video transitions.

**Long chains (`anchor`):** each redraw makes the creatures a little bigger and simpler, so after ~20 redraws the
wall is big cartoon monsters instead of a dense mural. `anchor: 0.35` blends 35% of the original mural into every
start image before the redraw, so its fine detail keeps coming back and the scale stays put however long the chain
is. Use it for anything past a few minutes (`shots/dog_trip_2h_morph.yaml`: 2 hours, 556 redraws, ~10 h on an M5;
`output.crf: 20` keeps the file near 3.5 GB). Long timelines render in bounded memory: each part builds its frames
only while it plays.

**Streaming render:** sequences are composited as they generate. A worker thread turns each finished part into
its own chunk in `runs/<shot>/chunks/` while the next AI redraw runs, so compositing costs almost no extra time.
Every `output.preview_every` parts (default 10) the chunks are joined into `runs/<shot>/so_far.mp4`, a video that
grows as the run goes and that you can watch at any time. Chunks are named by a hash of everything that shaped them,
so a restarted run reuses them. `final.mp4` is the same join at the end. (`--alpha` falls back to the old one-pass
render.)

### AI background (`background.mode: ai`)
Wan animates the mural (~7.5 min). It tends to melt and morph away without coming back, so the default
`background.ai.loop.mode: pingpong` plays it forward then backward, which is always seamless. `cut` looks for a
repeating cycle instead and only suits motion that actually repeats. Change `background.ai.prompt` or `seed`
for a different morph; the `effects` list still applies on top. See `shots/dog_trip_ai.yaml`.

### Background effects
Applied top to bottom. `period` is in seconds and gets snapped so the clip loops perfectly.

- `liquid_warp: { amplitude, scale, period }`: flowing distortion (amplitude in px, scale = 1/wavelength)
- `breathe_zoom: { amount, center: [x, y], period }`: in/out pulse
- `swirl: { strength, radius, center: [x, y], period }`: twisting vortex (strength in radians)
- `hue_cycle: { degrees, period }`: colors rotate through the spectrum
- `saturation_pulse: { amount, period }`

### Other images
Any image with a subject in front of a background and a ground band works. Set `subject.mask_prompt` to what SAM3 should cut out ("cat", "person"), `subject.prompt` to the motion, and `ground.top` to where the ground starts (fraction of the height).

## Layout
- `trippy/`: pipeline (`prep` → `subject` → `background`/`ground` → `composite`), `cli.py` holds the defaults
- `workflows/`: ComfyUI API graphs; inputs are patched by node title (`IN_*`), outputs read by title (`OUT_*`)
- `runs/<shot>/`: cached stage outputs (gitignored)
