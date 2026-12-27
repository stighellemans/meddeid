# OpenVINO INT8 on CPU

For a first run, follow the [short guide](../site/docs/workflows/openvino.md).
OpenVINO is an opt-in Python backend for x86-64 CPUs. The standard CPU
container uses PyTorch. Use Python 3.11 or later with an available OpenVINO
wheel. The base package still depends on PyTorch.

## Install and verify the Dutch model

```bash
python -m pip install "meddeid[server,openvino]==0.5.1"
meddeid model-info --model stighellemans/meddeid-dutch-synth --revision 4b32fe80929dd200a5a0d32e0b12857dd93a6db0 --backend openvino --verify-runtime
```

To stage a copy for a disconnected machine, download the pinned revision
on a connected host, then transfer the directory together with the Python
wheels for the target platform. The original PyTorch weights are optional.

```bash
hf download stighellemans/meddeid-dutch-synth --revision 4b32fe80929dd200a5a0d32e0b12857dd93a6db0 --exclude "model.safetensors" --local-dir ./model-int8
meddeid model-info --model ./model-int8 --offline --backend openvino --verify-runtime
```

## Measurements and limitations

A four-vCPU Windows VM with Intel Xeon Gold 6246R, AVX-512 VNNI and four
inference threads processed 178 synthetic documents as 212 inputs and 299
windows. The comparison used the same Dutch checkpoint and median wall time
over three runs per setting. It excludes PDF extraction and reconstruction.
Quality was measured separately on 300 synthetic notes with 3,598 labels.

| Runtime | Texts per request | Seconds | Exact F1 | Recall |
|---|---:|---:|---:|---:|
| PyTorch FP32 | 1 | 133.83 | 95.67% | 95.69% |
| OpenVINO INT8 | 1 | 36.34 | 95.60% | 95.69% |
| OpenVINO INT8 | 16 | 32.98 | 95.60% | 95.69% |

A separate single run of 0.5.0rc1 with OpenVINO 2026.5.1 took 39.37 and
35.75 seconds respectively. Both settings matched 3,443 labels exactly out
of 3,605 predictions. These figures do not predict end-to-end processing time.

In the original comparison one organization was partially exposed relative
to PyTorch, with no newly missed whole entities on the labeled set. On the
timing set, 23 characters across four documents that PyTorch masked remained
visible. These differences are a reason to compare individual spans locally.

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

## Preparing a custom model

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

## Repeat the synthetic acceptance check

Use Python 3.12 on x86-64 with the server and OpenVINO extras installed.
Run the first command online from a source checkout. It downloads the pinned
Dutch INT8 model and two public synthetic datasets. The second runs offline
with a temporary authenticated loopback service on a free port.

```bash
python -I scripts/openvino_fixtures.py fixtures
python -I scripts/openvino_acceptance.py --model fixtures/model --synthetic fixtures/synthetic --report acceptance.json
```

The check tests access control, single and batch responses, ordering and
ambiguous patient names. It scores exact offsets and labels on 300 notes
and times one warm pass over 212 inputs from 178 synthetic documents at
each batch size (1 and 16). Review the scores and timings in the report.
Only these two known input files are accepted.

For a paired comparison, run the second command first with version 0.5.0
and `--write-baseline reference.json`. This skips the new name examples
and stores offsets and labels locally. Install the candidate in the same
environment and repeat with `--compare reference.json`. The comparison
fails if F1 or recall drops, if an input loses non-whitespace masking or
if the two batch sizes disagree. Only aggregate results go into the report.
