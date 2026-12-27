# OpenVINO INT8 on CPU

MedDeID 0.5.0rc1 supports pre-quantized dual-head OpenVINO IR bundles on
x86-64 CPUs. Use Python 3.11 or newer with a compatible OpenVINO wheel.
The offline Windows candidate targets CPython 3.12 x64. The base package
still depends on PyTorch. OpenVINO runs only when explicitly selected.

Install from this checkout for development.

```bash
python -m pip install ".[server,openvino]"
meddeid model-info --model ./model-int8 --offline --backend openvino --verify-runtime
```

The example requires a staged directory. The regular Safetensors checkpoint
alone cannot serve INT8 requests. For an entirely local installation use the
candidate wheelhouse and its hash-locked installer.

## Model preparation

Use a trusted, calibrated IR exported from the same checkpoint and tokenizer.
The staging tool copies an existing quantized graph. It does not train,
convert or calibrate weights. Supply a short synthetic sentence that the
model recognizes as containing both an entity and ordinary words.

```bash
python -m deploy.stage_openvino --source ./original-model --xml ./ir/quant.xml \
  --target ./model-int8 --probe "Jan Peeters kwam op 12 maart 1972 op controle."
```

The adjacent `quant.bin` contains the weights. The tool stages the original
bundle metadata and tokenizer, plus `openvino/int8/model.xml`, `model.bin`
and `manifest.json`. The latter records SHA-256 values for the staged model
inputs and original checkpoint. The source checkpoint may be absent at
runtime. Verify the origin and outer checksum of the package independently.
Checksums alone cannot establish that the graph came from that checkpoint.

The graph uses two dynamic rank-two INT32 inputs (`input_ids`,
`attention_mask`) and two rank-three outputs (`bio_logits`, `label_logits`).
Use an NNCF INT8 IR with FakeQuantize activation nodes. The CPU plugin uses
one stream. Its FP32 hint applies to operations outside the quantized subgraph.
The runtime validates shapes and finite scores and checks the synthetic probe
before serving. A missing graph, unsupported device, failed probe or missing
OpenVINO installation fails startup. There is no automatic switch to PyTorch.

## Python and HTTP

```python
from meddeid import Deidentifier

engine = Deidentifier.from_pretrained(
    "./model-int8", backend="openvino", device="cpu", cpu_threads=4,
    openvino_precision="int8", language_profile="nl-BE", local_files_only=True,
)
try:
    result = engine("Jan Peeters komt op controle.")
finally:
    engine.close()
```

For the server set the following values in a private environment file.
Use the normal API key and local binding settings from the
[server guide](production.md). Keep model and language allowlists in force.

```dotenv
MEDDEID_MODEL=./model-int8
MEDDEID_OFFLINE=true
MEDDEID_BACKEND=openvino
MEDDEID_DEVICE=cpu
MEDDEID_OPENVINO_PRECISION=int8
MEDDEID_CPU_THREADS=4
MEDDEID_SERVING_PROFILE=latency
MEDDEID_WINDOW_BATCH_SIZE=32
MEDDEID_WORKERS=1
MEDDEID_MAX_CONCURRENT_REQUESTS=1
```

Existing clients can continue to call `/deidentify`. To combine independent
texts, send `/deidentify-batch`. Within one call the runtime groups windows
in 64-token length ranges and restores input order. The window limit applies
to a model invocation. Document boundaries, overlap and the full final
window follow the existing pipeline. Benchmark on the actual host, review
newly exposed spans and validate representative local examples before rollout.
To revert, select `torch` with the original full checkpoint and restart the
service, or route the client back to the original instance.
