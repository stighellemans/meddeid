"""Checksums for a pre-quantized MedDeID model directory."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .bundle import ModelBundle

IR_DIR = "openvino/int8"
IR_FILES = ("model.xml", "model.bin")
METADATA = ("bundle.json", "config.json", "tokenizer.json", "tokenizer_config.json")
OPTIONAL = ("special_tokens_map.json", "vocab.json", "merges.txt", "added_tokens.json")


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def validate_ir(bundle: ModelBundle) -> dict[str, Any]:
    """Bind the IR to the exact tokenizer, thresholds, labels and source checkpoint."""
    root = bundle.manifest_path.parent
    folder = root / IR_DIR
    path = folder / "manifest.json"
    if not path.is_file():
        raise ValueError(
            f"OpenVINO INT8 requires a converted bundle with {IR_DIR}/manifest.json"
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("format") != "meddeid.openvino.int8.v1":
        raise ValueError("unsupported OpenVINO INT8 manifest")
    if (
        bundle.tokenizer_path != root
        or bundle.encoder_config_path != root / "config.json"
    ):
        raise ValueError(
            "OpenVINO requires a self-contained tokenizer and config in the model root"
        )
    weights = data.get("source_weights_sha256")
    if (
        not isinstance(weights, str)
        or len(weights) != 64
        or set(weights) - set("0123456789abcdef")
    ):
        raise ValueError("invalid source_weights_sha256")
    if bundle.checkpoint_path.is_file() and digest(bundle.checkpoint_path) != weights:
        raise ValueError("OpenVINO source weights mismatch")
    expected = data.get("sha256")
    names = set(METADATA) | {f"{IR_DIR}/{name}" for name in IR_FILES}
    names.update(name for name in OPTIONAL if (root / name).is_file())
    if not isinstance(expected, dict) or set(expected) != names:
        raise ValueError("incomplete or unexpected OpenVINO file list")
    for name in sorted(names):
        if not (root / name).is_file() or digest(root / name) != expected[name]:
            raise ValueError(f"OpenVINO checksum mismatch or missing file: {name}")
    probe = data.get("synthetic_probe")
    if not isinstance(probe, str) or not 1 <= len(probe.strip()) <= 4096:
        raise ValueError("missing or invalid OpenVINO synthetic probe")
    return data
