"""Run an offline Dutch INT8 acceptance check with the public synthetic fixtures."""

import argparse
import hashlib
import json
import os
import platform
import secrets
import socket
import threading
import time
from contextlib import contextmanager
from http.client import HTTPConnection
from importlib.metadata import version
from pathlib import Path

CHECKSUMS = {
    "test.jsonl": "f1fc1a0447d1c447d742a1d32c1bb18393840665cc44d591eccc95e8cf3f5d01",
    "trace.jsonl": "f9eb8f5c2542e58be08ad25fc5ac659a558cc81c5cf85a1e02b8e77e80a647f8",
}
CONFLICT = "patient_caregiver_name_conflict"


def load_rows(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != CHECKSUMS[path.name]:
        raise ValueError(f"Expected the pinned public synthetic file {path.name}")
    rows = [json.loads(line) for line in data.splitlines()]
    for row in rows:
        meta = json.loads(row.get("metadata_json", "{}"))
        row["metadata"] = {k: meta[k] for k in ("patient", "caregivers") if k in meta}
    return rows


@contextmanager
def local_service(model):
    for name in list(os.environ):
        if name.startswith("MEDDEID_"):
            del os.environ[name]
    os.environ.update(
        HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", OPENVINO_TELEMETRY_OPTOUT="1",
        TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1", MEDDEID_OFFLINE="true",
        MEDDEID_MICROBATCH_ENABLED="false", MEDDEID_WINDOW_BATCH_SIZE="32",
    )
    import uvicorn
    from meddeid.server import create_app

    key = secrets.token_urlsafe(32)
    app = create_app(
        model=str(model.resolve()), backend="openvino", openvino_precision="int8",
        device="cpu", cpu_threads=4, language_profile="nl-BE", serving_profile="latency",
        max_concurrent_requests=1, api_key=key, require_api_key=True,
        docs_enabled=False, ui_enabled=False,
    )
    server = uvicorn.Server(uvicorn.Config(
        app, host="127.0.0.1", port=0, access_log=False, proxy_headers=False,
        log_level="warning", timeout_keep_alive=300,
    ))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        connection = HTTPConnection("127.0.0.1", port, timeout=180)
        try:
            until = time.monotonic() + 90
            while not server.started:
                if not thread.is_alive() or time.monotonic() > until:
                    raise RuntimeError("The temporary server failed to start")
                time.sleep(0.05)
            yield connection, key
        finally:
            connection.close()
            server.should_exit = True
            thread.join(timeout=10)


def post(conn, key, docs, batch):
    records = [{k: d[k] for k in ("text", "metadata", "render") if k in d} for d in docs]
    body = records[0]
    if batch:
        body = {"documents": [dict(row, document_id=str(i)) for i, row in enumerate(records)]}
    headers = {"Content-Type": "application/json"}
    if key:
        headers["X-API-Key"] = key
    conn.request("POST", "/deidentify-batch" if batch else "/deidentify",
                 json.dumps(body, ensure_ascii=False).encode(), headers)
    response = conn.getresponse()
    content = response.read()
    if response.status != (200 if key else 401):
        raise RuntimeError(f"Unexpected API status {response.status}")
    if not key:
        return []
    value = json.loads(content)
    if not batch:
        return [value]
    outputs = value["documents"]
    if [r["document_id"] for r in outputs] != [str(i) for i in range(len(docs))]:
        raise RuntimeError("Batch order or size changed")
    return outputs


def smoke(conn, key, rows, check_names):
    conn.request("GET", "/health")
    response = conn.getresponse()
    if response.status != 200 or not json.loads(response.read())["ready"]:
        raise RuntimeError("Health check failed")
    post(conn, None, rows[:1], False)
    first = post(conn, key, rows[:1], False)[0]
    pair = post(conn, key, rows[:2], True)
    if not first["spans"] or not pair[0]["spans"] or first["deid_text"] == rows[0]["text"]:
        raise RuntimeError("Synthetic redaction failed")
    if check_names:
        metadata = {
            "patient": {"given_name": "Lotte", "family_name": "Peeters"},
            "caregivers": [{"given_name": "Lars", "family_name": "Peeters"}],
        }
        docs = [dict(text=text, metadata=metadata, render={"categories": ["Name:Patient"]})
                for text in ("L. Peeters", "Lotte Marie Peeters / Dr. Lars Peeters")]
        for outputs in ([post(conn, key, [d], False)[0] for d in docs], post(conn, key, docs, True)):
            if ([r["deid_text"] for r in outputs] != ["[Name:Patient]", "[Name:Patient] / Dr. Lars Peeters"]
                    or [w["code"] for w in outputs[0].get("warnings", [])] != [CONFLICT]
                    or any(w["code"] == CONFLICT for w in outputs[1].get("warnings", []))):
                raise RuntimeError("Patient/caregiver regression")


def spans(row):
    return sorted([[s["begin"], s["end"], s["label"]] for s in row["spans"]])


def coverage(items):
    return {i for start, end, _ in items for i in range(start, end)}


def compare(rows, before, after):
    changes = lost = gained = exposed = missed = 0
    for row, left, right in zip(rows, before, after, strict=True):
        changes += left != right
        a, b = coverage(left), coverage(right)
        removed = {i for i in a - b if not row["text"][i].isspace()}
        lost += len(removed)
        gained += sum(not row["text"][i].isspace() for i in b - a)
        for span in row.get("spans", []):
            region = set(range(span["begin"], span["end"]))
            exposed += bool(region & removed)
            missed += bool(region & a) and not bool(region & b)
    return dict(changed_inputs=changes, lost_nonspace=lost, gained_nonspace=gained,
                gold_with_loss=exposed, newly_missed=missed)


def measure(conn, key, rows, trace, size):
    def run(group):
        return [result for i in range(0, len(group), size)
                for result in post(conn, key, group[i:i+size], size > 1)]
    labelled = run(rows)
    found = [spans(r) for r in labelled]
    hits = predicted = gold = 0
    for item, actual in zip(rows, found, strict=True):
        expected = spans(item)
        hits += len(set(map(tuple, expected)) & set(map(tuple, actual)))
        predicted += len(actual)
        gold += len(expected)
    post(conn, key, trace[:size], size > 1)
    start = time.perf_counter()
    timed = run(trace)
    seconds = time.perf_counter() - start
    metrics = dict(
        batch=size, tp=hits, predicted=predicted, gold=gold,
        f1_pct=round(200 * hits / (gold + predicted), 4),
        recall_pct=round(100 * hits / gold, 4), seconds=round(seconds, 4),
        documents_s=round(178 / seconds, 4),
        conflict_warnings=sum(any(w["code"] == CONFLICT for w in r.get("warnings", []))
                              for r in labelled),
    )
    return metrics, {"test": found, "trace": [spans(r) for r in timed]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--synthetic", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write-baseline", type=Path)
    group.add_argument("--compare", type=Path)
    args = parser.parse_args()
    rows, trace = (load_rows(args.synthetic / name) for name in CHECKSUMS)
    shape = (len(rows), sum(len(r["spans"]) for r in rows), len(trace),
             len({r["group"] for r in trace}), sum(r["windows"] for r in trace),
             sum(r["tokens"] for r in trace))
    if shape != (300, 3598, 212, 178, 299, 95046):
        raise ValueError("Unexpected synthetic fixtures")
    baseline = json.loads(args.compare.read_bytes()) if args.compare else None
    report = dict(meddeid=version("meddeid"), openvino=version("openvino"), threads=4,
                  platform=platform.system(), machine=platform.machine(),
                  gold_documents=300, inputs=212, documents=178, windows=299, tokens=95046, results=[])
    if baseline:
        report["baseline"] = baseline["metrics"]
    problems = []
    first = None
    with local_service(args.model) as (conn, key):
        smoke(conn, key, rows, not args.write_baseline)
        for index, size in enumerate((1, 16)):
            result, output = measure(conn, key, rows, trace, size)
            if first is None:
                first = output
            elif first != output:
                problems.append("Predicted spans differ by batch size")
            if baseline:
                reference = baseline["metrics"]["results"][index]
                for field in ("f1_pct", "recall_pct"):
                    if result[field] < reference[field]:
                        problems.append(f"Lower {field} at batch {size}")
                for name, records in (("test", rows), ("trace", trace)):
                    delta = compare(records, baseline["spans"][name], output[name])
                    result[name] = delta
                    if delta["lost_nonspace"] or delta["newly_missed"]:
                        problems.append(f"Reduced masking on {name} at batch {size}")
            report["results"].append(result)
            print(json.dumps(result), flush=True)
    report["failed"] = problems
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if problems:
        raise SystemExit(", ".join(problems))
    if args.write_baseline:
        args.write_baseline.write_text(json.dumps(dict(metrics=report, spans=first)), encoding="utf-8")


if __name__ == "__main__":
    main()
