"""Shared paths and small I/O helpers."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Iterable, Iterator

# COMPBENCH_ROOT lets the smoke test run the whole pipeline in a scratch folder.
ROOT = Path(os.environ.get("COMPBENCH_ROOT", Path(__file__).resolve().parent.parent))
DATA = ROOT / "data"
PROMPTS_DIR = DATA / "prompts"
IMAGES_DIR = DATA / "images"
DETECTIONS_DIR = DATA / "detections"
RESULTS = ROOT / "results"
VERDICTS_DIR = RESULTS / "verdicts"
TABLES_DIR = RESULTS / "tables"
FIGURES_DIR = RESULTS / "figures"
HUMAN_DIR = ROOT / "human"
CONFIGS = ROOT / "configs"

MODELS = ("sd15", "sdxl")
SKILLS = ("counting", "colour", "spatial")
SEEDS = (0, 1, 2, 3)


def read_jsonl(path: Path | str) -> list[dict]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def iter_jsonl(path: Path | str) -> Iterator[dict]:
    path = Path(path)
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path | str, records: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def append_jsonl(path: Path | str, record: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode("utf-8")).hexdigest()


def load_json(path: Path | str):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path | str, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n")


def image_id(prompt_id: str, seed: int) -> str:
    return f"{prompt_id}_s{seed}"


def image_path(split: str, model: str, prompt_id: str, seed: int) -> Path:
    return IMAGES_DIR / split / model / f"{image_id(prompt_id, seed)}.png"


def load_prompts(split: str = "test", check_lock: bool = True) -> list[dict]:
    path = PROMPTS_DIR / f"{split}.jsonl"
    if check_lock:
        verify_prompt_lock(split)
    return read_jsonl(path)


def verify_prompt_lock(split: str) -> str:
    """Refuse to run on a prompt file whose hash differs from the frozen lock."""
    lock_path = PROMPTS_DIR / "prompts.lock.json"
    path = PROMPTS_DIR / f"{split}.jsonl"
    if not lock_path.exists():
        raise SystemExit(f"No prompt lock at {lock_path}; run `python -m compbench.prompts` first.")
    lock = load_json(lock_path)
    actual = sha256_file(path)
    expected = lock["files"][f"{split}.jsonl"]
    if actual != expected:
        raise SystemExit(
            f"{path.name} hash {actual[:12]} does not match frozen lock {expected[:12]}. "
            "The prompt suite is frozen; regenerate the lock only before any image exists."
        )
    return actual
