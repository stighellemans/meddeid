"""Make a deterministic timing trace from the public synthetic training corpus."""

import hashlib
import json
import random
from pathlib import Path

TRAIN_SHA = "98c7b50cbdc5eb946f91ac326b6776fa1b31c20a3e5c25beb9066afb2b6f35f4"
TEST_SHA = "f1fc1a0447d1c447d742a1d32c1bb18393840665cc44d591eccc95e8cf3f5d01"
TRACE_SHA = "f9eb8f5c2542e58be08ad25fc5ac659a558cc81c5cf85a1e02b8e77e80a647f8"
MODEL_REVISION = "4b32fe80929dd200a5a0d32e0b12857dd93a6db0"
MODEL = "stighellemans/meddeid-dutch-synth"


def check(path, expected):
    sha = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            sha.update(chunk)
    if sha.hexdigest() != expected:
        raise ValueError(f"{path.name} differs from pinned public input")


def schedule():
    # One plausible allocation. Each two-pass document contributes 1+1 windows.
    rng = random.Random(2646)
    groups = [("url", [1])] * 14 + [("two-pass", [1, 1])] * 34
    for windows, count in [(1, 68), (2, 46), (3, 7), (4, 9)]:
        groups.extend([("single", [windows])] * count)
    rng.shuffle(groups)
    return [
        (doc, kind, windows)
        for doc, (kind, sizes) in enumerate(groups)
        for windows in sizes
    ]


def generate(pipeline, corpus):
    rng = random.Random(7624)
    source = iter(corpus)

    def prepare(text):
        return pipeline.prepare_document(record_id="synthetic", text=text, metadata={})

    requests = schedule()
    ranges = {1: (120, 450), 2: (540, 920), 3: (985, 1380), 4: (1410, 1640)}
    lengths = [rng.randint(*ranges[w]) for _, _, w in requests]
    urls = {
        i: f"https://hospital.example.org/records/report/{i:03d}?visit=20261226&lang=nl"
        for i, (_, kind, _) in enumerate(requests)
        if kind == "url"
    }
    for i, url in urls.items():
        lengths[i] = prepare(url).token_count
    # Match the reported source-token total before the unchanged overlap logic.
    delta = 95046 - sum(lengths)
    for i, (_, kind, w) in enumerate(requests):
        if kind == "url":
            continue
        lo, hi = ranges[w]
        step = max(lo - lengths[i], min(hi - lengths[i], delta))
        lengths[i] += step
        delta -= step
    if delta:
        raise RuntimeError("unachievable token distribution")
    result = []
    used = set()
    for i, ((doc, kind, w), length) in enumerate(zip(requests, lengths, strict=True)):
        if i in urls:
            text = urls[i]
        else:
            for _ in range(100):
                text = next(source)
                while (p := prepare(text)).token_count < length:
                    text += "\n" + next(source)
                end = p.offsets[length - 1][1]
                text = text[:end]
                if text not in used and prepare(text).token_count == length:
                    break
        p = prepare(text)
        if p.token_count != length or len(p.window_spans) != w or text in used:
            raise ValueError("unexpected synthetic document")
        used.add(text)
        result.append(
            {"group": doc, "kind": kind, "text": text, "windows": w, "tokens": length}
        )
    return result


def write_trace(model, train, test, output):
    from meddeid.bundle import load_model_bundle
    from meddeid.pipeline.core import DeidentificationPipeline

    check(train, TRAIN_SHA)
    check(test, TEST_SHA)
    bundle = load_model_bundle(model / "bundle.json", validate_package=True, require_weights=False)
    pipeline = DeidentificationPipeline(bundle)
    with test.open(encoding="utf-8") as file:
        held_out = {json.loads(line)["text"] for line in file}
    with train.open(encoding="utf-8") as file:
        texts = list(dict.fromkeys(json.loads(line)["text"] for line in file))
    texts = [text for text in texts if text.strip() and text not in held_out]
    random.Random(144).shuffle(texts)
    # Reserve the original calibration set.
    trace = generate(pipeline, texts[128:])
    output.write_bytes(b"".join(
        (json.dumps(row, ensure_ascii=False) + "\n").encode() for row in trace
    ))
    check(output, TRACE_SHA)


def prepare(root):
    from huggingface_hub import hf_hub_download, snapshot_download

    model = root / "model"
    folder = root / "synthetic"
    folder.mkdir(parents=True, exist_ok=True)
    snapshot_download(MODEL, revision=MODEL_REVISION, local_dir=model,
                      allow_patterns=["*.json", "*.txt", "openvino/int8/*"])
    for kind, split, revision in (
        ("benchmark", "test", "45c601bccaf5e0ba5c5fabf55384a9b4c5b5346a"),
        ("corpus", "train", "c42490093a2c265e906ae213e175c81481cceea3"),
    ):
        source = hf_hub_download(
            f"stighellemans/meddeid-dutch-synthetic-{kind}", f"data/{split}.jsonl",
            repo_type="dataset", revision=revision,
        )
        (folder / f"{split}.jsonl").write_bytes(Path(source).read_bytes())
    write_trace(model, folder / "train.jsonl", folder / "test.jsonl", folder / "trace.jsonl")


if __name__ == "__main__":
    import sys

    prepare(Path(sys.argv[1]).resolve())
