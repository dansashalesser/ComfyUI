"""Minimal client for a local ComfyUI server: upload, patch an API-format workflow by node title, run, fetch images."""
import io
import json
import time
import uuid
from pathlib import Path

import numpy as np
import requests
from PIL import Image

COMFY_DIR = Path(__file__).resolve().parents[2]  # trippy-walk lives inside the ComfyUI checkout
START_HINT = f"cd {COMFY_DIR} && .venv/bin/python main.py --listen 127.0.0.1 --port 8188"


class Comfy:
    def __init__(self, url):
        self.url = url.rstrip("/")
        self.client_id = uuid.uuid4().hex
        try:
            requests.get(f"{self.url}/system_stats", timeout=5).raise_for_status()
        except requests.RequestException as e:
            raise SystemExit(f"ComfyUI is not reachable at {self.url} ({e}).\nStart it with:\n  {START_HINT}")

    def upload(self, image, name):
        buf = io.BytesIO()
        Image.fromarray(image).save(buf, format="PNG")
        r = requests.post(
            f"{self.url}/upload/image",
            files={"image": (name, buf.getvalue(), "image/png")},
            data={"overwrite": "true"},
        )
        r.raise_for_status()
        d = r.json()
        return f"{d['subfolder']}/{d['name']}" if d.get("subfolder") else d["name"]

    def run(self, workflow_path, patches, label):
        """Run a workflow. patches maps node title -> {input: value}. Returns {node title: [uint8 HxWx3 images]}."""
        graph = json.loads(Path(workflow_path).read_text())
        by_title = {node["_meta"]["title"]: node for node in graph.values()}
        for title, inputs in patches.items():
            by_title[title]["inputs"].update(inputs)

        r = requests.post(f"{self.url}/prompt", json={"prompt": graph, "client_id": self.client_id})
        if r.status_code != 200:
            raise RuntimeError(f"ComfyUI rejected {Path(workflow_path).name}: {r.text}")
        prompt_id = r.json()["prompt_id"]

        start = time.monotonic()
        last_report = start
        while True:
            history = requests.get(f"{self.url}/history/{prompt_id}").json()
            if prompt_id in history:
                break
            now = time.monotonic()
            if now - last_report >= 30:
                print(f"  [{label}] running in ComfyUI... {int(now - start)}s", flush=True)
                last_report = now
            time.sleep(2)

        entry = history[prompt_id]
        status = entry.get("status", {})
        if status.get("status_str") == "error":
            errors = [m[1] for m in status.get("messages", []) if m[0] == "execution_error"]
            detail = errors[0].get("exception_message", errors[0]) if errors else status
            raise RuntimeError(f"ComfyUI failed running {label}: {detail}")
        print(f"  [{label}] done in {int(time.monotonic() - start)}s", flush=True)

        out = {}
        for node_id, node_out in entry["outputs"].items():
            out[graph[node_id]["_meta"]["title"]] = [self._fetch(img) for img in node_out.get("images", [])]
        return out

    def _fetch(self, img):
        r = requests.get(f"{self.url}/view", params={"filename": img["filename"], "subfolder": img["subfolder"], "type": img["type"]})
        r.raise_for_status()
        return np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB"))
