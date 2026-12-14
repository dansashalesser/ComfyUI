"""Per-stage cache: a stage is fresh when its key.txt matches the hash of everything it depends on."""
import hashlib
import json
from pathlib import Path


def make_key(*parts):
    h = hashlib.sha256()
    for part in parts:
        h.update(json.dumps(part, sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def is_fresh(stage_dir, key):
    key_file = Path(stage_dir) / "key.txt"
    return key_file.exists() and key_file.read_text() == key


def mark_fresh(stage_dir, key):
    (Path(stage_dir) / "key.txt").write_text(key)
