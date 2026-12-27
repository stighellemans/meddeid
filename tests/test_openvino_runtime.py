import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from meddeid_core.taxonomy import BERT_ENTITY_LABELS

from deploy.stage_openvino import stage
from meddeid import Deidentifier, cli, load_model_bundle
from meddeid.model_inspection import inspect_model
from meddeid.model_source import resolve_model_source
from meddeid.openvino_artifact import IR_DIR, digest, validate_ir
from meddeid.pipeline.types import PreparedWindow
from meddeid.runtime import OpenVINORuntime
from meddeid.server import create_app


@pytest.fixture
def model(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    bundle = {
        "bundle_version": "meddeid.bundle.v1",
        "artifact_version": "1",
        "model_version": "1",
        "name": "example",
        "base_encoder": "example/encoder",
        "task": "dual_head_token_classification",
        "hidden_size": 768,
        "weights": {"filename": "model.safetensors", "format": "safetensors"},
        "tokenizer_path": ".",
        "encoder_config": "config.json",
        "labels": {"bio": ["O", "B", "I"], "entity": list(BERT_ENTITY_LABELS)},
        "inference": {"max_length": 512, "overlap": 64, "min_entity_score": 0.0},
        "postprocess": {"profiles": [{"profile_id": "nl-BE"}]},
    }
    (source / "bundle.json").write_text(json.dumps(bundle))
    for name in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "model.safetensors",
        "graph.xml",
        "graph.bin",
    ):
        (source / name).write_bytes(name.encode())
    folder = tmp_path / "candidate"
    stage(source, source / "graph.xml", folder, "This example mentions Jan.")
    return load_model_bundle(
        folder / "bundle.json", validate_package=True, require_weights=False
    )


def window(length, token=1):
    return PreparedWindow(
        0, 0, length - 2, [token] * length, [1] * length, [1] + [0] * (length - 2) + [1]
    )


class FakeCPU:
    def __init__(self):
        self.batches = []
        self.failure = None

    def read_model(self, xml, weights):
        assert Path(xml).name == "model.xml" and Path(weights).name == "model.bin"
        return SimpleNamespace(
            get_ops=lambda: [SimpleNamespace(get_type_name=lambda: "FakeQuantize")]
        )

    def compile_model(self, model, device, props):
        assert device == "CPU" and props["NUM_STREAMS"] == 1
        self.threads = props["INFERENCE_NUM_THREADS"]
        return SimpleNamespace(output=str, create_infer_request=lambda: self)

    def infer(self, feed, **kwargs):
        ids = feed["input_ids"]
        assert ids.dtype == np.int32 and ids.shape == feed["attention_mask"].shape
        self.batches.append(feed["attention_mask"].sum(axis=1).tolist())
        bio = np.zeros((*ids.shape, 3))
        labels = np.zeros((*ids.shape, len(BERT_ENTITY_LABELS)))
        labels[:, :, 0] = ids
        if self.failure != "collapsed":
            bio[:, 1, 1] = 4
        if self.failure == "nan":
            labels[0, 0, 0] = np.nan
        if self.failure == "shape":
            bio = bio[:, :, :2]
        return {"bio_logits": bio, "label_logits": labels}


@pytest.fixture
def cpu(monkeypatch):
    core = FakeCPU()
    monkeypatch.setattr("meddeid.runtime.openvino.platform.machine", lambda: "AMD64")
    monkeypatch.setitem(
        sys.modules, "openvino", SimpleNamespace(Core=lambda: core, __version__="test")
    )
    monkeypatch.setattr(
        "meddeid.api.DeidentificationPipeline",
        lambda bundle: SimpleNamespace(
            bio_o_id=0,
            prepare_document=lambda **kw: kw,
            prepare_state=lambda *args: SimpleNamespace(windows=[window(9)]),
        ),
    )
    return core


def test_verified_runtime_buckets_bounds_unpads_and_restores_order(model, cpu):
    engine = Deidentifier.from_pretrained(
        model.manifest_path.parent,
        backend="openvino",
        cpu_threads=3,
        max_windows_per_batch=2,
        local_files_only=True,
    )
    assert cpu.threads == 3
    assert engine.model_info()["runtime"]["ready"]
    runtime = engine.runtime
    assert runtime.infer_windows([]) == []
    items = [window(n, i + 1) for i, n in enumerate([512, 25, 512, 37, 500, 65])]
    preds = runtime.infer_windows(items)
    assert cpu.batches == [[9], [512, 512], [500], [25, 37], [65]]
    assert [len(x.bio_logits) for x in preds] == [w.sequence_length for w in items]
    assert [x.label_logits[-1, 0] for x in preds] == list(range(1, 7))
    with pytest.raises(ValueError, match="length"):
        runtime.infer_windows([window(513)])
    engine.close()
    assert not runtime.healthcheck()["ready"]
    with pytest.raises(RuntimeError, match="closed"):
        runtime.infer_windows(items)


@pytest.mark.parametrize("failure", ["collapsed", "nan", "shape"])
def test_failed_probe_prevents_serving(model, cpu, failure):
    cpu.failure = failure
    with pytest.raises(RuntimeError, match="probe|scores"):
        Deidentifier.from_pretrained(model.manifest_path.parent, backend="openvino")


@pytest.mark.parametrize(
    "name",
    [
        "bundle.json",
        "tokenizer.json",
        "config.json",
        f"{IR_DIR}/model.bin",
        f"{IR_DIR}/model.xml",
        "model.safetensors",
    ],
)
def test_rejects_mismatched_asset(model, name):
    (model.manifest_path.parent / name).write_bytes(b"wrong")
    with pytest.raises(ValueError, match="mismatch"):
        validate_ir(model)


def test_weight_free_metadata_and_default_backend(model):
    folder = model.manifest_path.parent
    info = inspect_model(folder, backend="openvino")
    assert info["model_files"]["weights_present"]
    assert info["model_files"]["weights_path"] == str(folder / IR_DIR / "model.bin")
    assert info["model"]["weights_format"] == "openvino_ir"
    assert not model.checkpoint_path.exists()
    assert validate_ir(model)["source_weights_sha256"] == digest(
        folder.parent / "source/model.safetensors"
    )
    with pytest.raises(ValueError, match="weights"):
        Deidentifier.from_pretrained(folder)
    (folder / IR_DIR / "manifest.json").unlink()
    with pytest.raises(ValueError, match="converted bundle"):
        inspect_model(folder, backend="openvino")


def test_optional_dependency_and_architecture(model, monkeypatch):
    monkeypatch.setattr("meddeid.runtime.openvino.platform.machine", lambda: "arm64")
    with pytest.raises(RuntimeError, match="x86-64"):
        OpenVINORuntime(model)
    monkeypatch.setattr("meddeid.runtime.openvino.platform.machine", lambda: "AMD64")
    monkeypatch.setitem(sys.modules, "openvino", None)
    with pytest.raises(RuntimeError, match="Install meddeid"):
        OpenVINORuntime(model)


@pytest.mark.parametrize(
    "options",
    [
        {"cpu_threads": 0},
        {"max_windows_per_batch": -1},
        {"openvino_precision": "fp16"},
        {"device": "cuda"},
    ],
)
def test_bad_options(model, options):
    with pytest.raises(ValueError):
        Deidentifier.from_pretrained(
            model.manifest_path.parent, backend="openvino", **options
        )


def test_hub_filters_ir_only_when_selected(tmp_path, monkeypatch):
    calls = []

    def download(**kwargs):
        calls.append(kwargs["allow_patterns"])
        return str(tmp_path)

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download)
    )
    for active in (False, True):
        resolve_model_source(
            "example/model",
            local_files_only=True,
            include_openvino=active,
            include_weights=not active,
        )
    assert "model.safetensors" in calls[0] and "model.safetensors" not in calls[1]
    assert f"{IR_DIR}/model.bin" in calls[1] and f"{IR_DIR}/model.bin" not in calls[0]


def test_cli_and_http_select_openvino_only_on_request(model, cpu, monkeypatch, capsys):
    path = str(model.manifest_path.parent)
    assert (
        cli.main(
            [
                "model-info",
                "--model",
                path,
                "--backend",
                "openvino",
                "--cpu-threads",
                "2",
                "--verify-runtime",
                "--offline",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["runtime"]["threads"] == 2
    monkeypatch.setenv("MEDDEID_BACKEND", "openvino")
    monkeypatch.setenv("MEDDEID_CPU_THREADS", "3")
    monkeypatch.setenv("MEDDEID_OPENVINO_PRECISION", "int8")
    app = create_app(model=path, require_api_key=True, api_key="test-key")
    assert app and cpu.threads == 3
