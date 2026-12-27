"""Stage a trusted, already quantized NNCF IR with its source MedDeID metadata."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from meddeid.bundle import load_model_bundle
from meddeid.openvino_artifact import IR_DIR, METADATA, OPTIONAL, digest, validate_ir


def stage(source: Path, xml: Path, target: Path, probe: str) -> None:
    bundle = load_model_bundle(source / "bundle.json", validate_package=True)
    if bundle.weights_format != "safetensors":
        raise ValueError("use the original Safetensors bundle used to export this IR")
    target.mkdir(parents=True, exist_ok=False)
    ir = target / IR_DIR
    ir.mkdir(parents=True)
    files = {}
    for name in (*METADATA, *OPTIONAL):
        if name in METADATA or (source / name).is_file():
            shutil.copyfile(source / name, target / name)
            files[name] = digest(target / name)
    for name in (
        "README.md",
        "LICENSE",
        "NOTICE",
        "MEDDEID-PRIVATE-FINE-TUNING-EXCEPTION-1.0.txt",
        "MODEL_PROVENANCE.json",
    ):
        if (source / name).is_file():
            shutil.copyfile(source / name, target / name)
    for suffix in (".xml", ".bin"):
        name = "model" + suffix
        shutil.copyfile(xml.with_suffix(suffix), ir / name)
        files[f"{IR_DIR}/{name}"] = digest(ir / name)
    manifest = {
        "format": "meddeid.openvino.int8.v1",
        "sha256": files,
        "source_weights_sha256": digest(bundle.checkpoint_path),
        "synthetic_probe": probe,
    }
    (ir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    validate_ir(
        load_model_bundle(
            target / "bundle.json", validate_package=True, require_weights=False
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--xml", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument(
        "--probe",
        required=True,
        help="Synthetic text containing both entities and ordinary words",
    )
    args = parser.parse_args()
    stage(args.source, args.xml, args.target, args.probe)
