"""Decompose the still: subject mask (SAM3 via ComfyUI) and a clean plate with the subject painted out."""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

WORKFLOWS = Path(__file__).resolve().parent.parent / "workflows"


def load_input(path, width, height):
    img = Image.open(path).convert("RGB").resize((width, height), Image.LANCZOS)
    return np.asarray(img)


def largest_component(mask):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        raise RuntimeError("SAM3 found nothing for subject.mask_prompt; try a different prompt or lower subject.mask_threshold")
    return labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


def clean_plate(image, mask, ground_top):
    """Paint the subject out. Wall and ground are filled separately so neither borrows the other's colors."""
    hole = cv2.dilate(mask.astype(np.uint8) * 255, np.ones((15, 15), np.uint8))
    plate = image.copy()
    wall = np.zeros_like(image[:ground_top])
    cv2.xphoto.inpaint(image[:ground_top], 255 - hole[:ground_top], wall, cv2.xphoto.INPAINT_FSR_FAST)  # mask: 0 = fill
    plate[:ground_top] = wall
    plate[ground_top:] = cv2.inpaint(image[ground_top:], hole[ground_top:], 9, cv2.INPAINT_TELEA)
    return plate


def run(cfg, comfy, image, stage_dir):
    name = comfy.upload(image, "trippy_input.png")
    out = comfy.run(
        WORKFLOWS / "still_mask.api.json",
        {
            "IN_image": {"image": name},
            "IN_mask_prompt": {"text": cfg["subject"]["mask_prompt"]},
            "IN_detect": {"threshold": cfg["subject"]["mask_threshold"]},
        },
        label="still mask",
    )
    mask = largest_component(out["OUT_mask"][0][..., 0] > 127)

    plate = clean_plate(image, mask, int(cfg["ground"]["top"] * image.shape[0]))

    ys, xs = np.nonzero(mask)
    meta = {"bbox": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]}

    Image.fromarray(image).save(stage_dir / "input.png")
    Image.fromarray(mask.astype(np.uint8) * 255).save(stage_dir / "mask.png")
    Image.fromarray(plate).save(stage_dir / "plate.png")
    (stage_dir / "meta.json").write_text(json.dumps(meta))
    return load(stage_dir)


def load(stage_dir):
    return {
        "image": np.asarray(Image.open(stage_dir / "input.png")),
        "mask": np.asarray(Image.open(stage_dir / "mask.png")) > 127,
        "plate": np.asarray(Image.open(stage_dir / "plate.png")),
        **json.loads((stage_dir / "meta.json").read_text()),
    }
