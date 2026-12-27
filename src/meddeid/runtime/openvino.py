"""CPU execution of pre-quantized dual-head OpenVINO IR bundles."""

from __future__ import annotations

import platform
from collections import defaultdict
from typing import Any

import numpy as np

from ..bundle import ModelBundle
from ..openvino_artifact import IR_DIR, validate_ir
from ..pipeline.types import PreparedWindow, WindowPrediction
from .base import InferenceRuntime


class OpenVINORuntime(InferenceRuntime):
    """Use one synchronous CPU request under the Deidentifier inference lock."""

    device = "cpu"

    def __init__(
        self,
        bundle: ModelBundle,
        *,
        threads: int = 4,
        max_windows_per_batch: int = 32,
    ) -> None:
        for name, value in (
            ("cpu_threads", threads),
            ("max_windows_per_batch", max_windows_per_batch),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if platform.machine().lower() not in ("amd64", "x86_64"):
            raise RuntimeError("This OpenVINO INT8 backend requires an x86-64 CPU")
        metadata = validate_ir(bundle)
        try:
            import openvino as ov
        except (ImportError, OSError) as exc:
            raise RuntimeError(
                "Cannot load OpenVINO. Install meddeid[openvino] and its native runtime"
            ) from exc

        self.max_windows_per_batch = max_windows_per_batch
        self.threads = threads
        self._bundle = bundle
        self._probe = metadata["synthetic_probe"]
        self._ir_sha = metadata["sha256"][f"{IR_DIR}/model.bin"]
        self._source_sha = metadata["source_weights_sha256"]
        self._version = ov.__version__
        self._verified = False
        folder = bundle.manifest_path.parent / IR_DIR
        core = ov.Core()
        model = core.read_model(str(folder / "model.xml"), str(folder / "model.bin"))
        if not any(node.get_type_name() == "FakeQuantize" for node in model.get_ops()):
            raise ValueError("expected an INT8 IR with activation quantization")
        # Use full precision for the operations outside the quantized subgraph.
        self._compiled = core.compile_model(
            model,
            "CPU",
            {
                "INFERENCE_NUM_THREADS": threads,
                "NUM_STREAMS": 1,
                "ENABLE_CPU_PINNING": False,
                "INFERENCE_PRECISION_HINT": "f32",
            },
        )
        self._outputs = tuple(
            self._compiled.output(name) for name in ("bio_logits", "label_logits")
        )
        self._request = self._compiled.create_infer_request()

    def verify(self, pipeline: Any) -> None:
        """Reject a collapsed model before serving, using only the bundle's synthetic probe."""
        doc = pipeline.prepare_document(
            record_id="probe", text=self._probe, metadata={}
        )
        windows = pipeline.prepare_state(0, doc).windows
        classes: set[int] = set()
        for window, prediction in zip(
            windows, self.infer_windows(windows), strict=True
        ):
            keep = ~np.asarray(window.special_tokens_mask, dtype=bool)
            classes.update(prediction.bio_logits[keep].argmax(axis=1).tolist())
        if len(classes) < 2 or pipeline.bio_o_id not in classes:
            raise RuntimeError(
                "OpenVINO startup probe failed to distinguish entities from ordinary tokens"
            )
        self._verified = True

    def infer_windows(self, windows: list[PreparedWindow]) -> list[WindowPrediction]:
        if self._request is None:
            raise RuntimeError("OpenVINO runtime closed")
        groups: dict[int, list[int]] = defaultdict(list)
        for i, win in enumerate(windows):
            if not 1 <= win.sequence_length <= self._bundle.inference.max_length:
                raise ValueError("invalid OpenVINO window length")
            groups[(win.sequence_length - 1) // 64].append(i)
        result: dict[int, WindowPrediction] = {}
        limit = self.max_windows_per_batch
        for indices in groups.values():
            for offset in range(0, len(indices), limit):
                ids = indices[offset : offset + limit]
                block = [windows[i] for i in ids]
                width = max(w.sequence_length for w in block)
                inputs = {
                    name: np.asarray(
                        [
                            getattr(w, name) + [0] * (width - w.sequence_length)
                            for w in block
                        ],
                        dtype=np.int32,
                    )
                    for name in ("input_ids", "attention_mask")
                }
                out = self._request.infer(inputs, share_inputs=True, share_outputs=True)
                bio, labels = (out[port] for port in self._outputs)
                for scores, names in (
                    (bio, self._bundle.bio_labels),
                    (labels, self._bundle.entity_labels),
                ):
                    if (
                        scores.shape != (len(block), width, len(names))
                        or not np.isfinite(scores).all()
                    ):
                        raise RuntimeError("OpenVINO returned invalid model scores")
                for row, i in enumerate(ids):
                    n = windows[i].sequence_length
                    # The next inference reuses OpenVINO's output buffers.
                    result[i] = WindowPrediction(
                        bio[row, :n].astype(np.float64),
                        labels[row, :n].astype(np.float64),
                    )
        return [result[i] for i in range(len(windows))]

    def healthcheck(self) -> dict[str, Any]:
        ready = self._verified and self._request is not None
        return {
            "status": "ok" if ready else "unavailable",
            "ready": ready,
            "backend": "openvino",
            "device": self.device,
            "precision": "int8",
            "threads": self.threads,
            "version": self._version,
            "max_windows_per_batch": self.max_windows_per_batch,
            "source_weights_sha256": self._source_sha,
            "ir_weights_sha256": self._ir_sha,
        }

    def close(self) -> None:
        self._request = None
        self._outputs = ()
        self._compiled = None
