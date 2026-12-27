import pytest

from scripts.openvino_acceptance import compare, load_rows
from scripts.openvino_fixtures import schedule


def test_trace_shape():
    plan = schedule()
    assert len(plan) == 212
    assert len({doc for doc, _, _ in plan}) == 178
    assert sum(windows for _, _, windows in plan) == 299


def test_only_pinned_public_fixtures_are_accepted(tmp_path):
    source = tmp_path / "trace.jsonl"
    source.write_bytes(b"{}")
    with pytest.raises(ValueError, match="pinned"):
        load_rows(source)


def test_reclassification_does_not_count_as_reduced_masking():
    rows = [{"text": "Ann ", "spans": [{"begin": 0, "end": 3}]}]
    before = [[[0, 4, "Name:Caregiver"]]]
    after = [[[0, 3, "Name:Patient"]]]
    assert compare(rows, before, after) == {
        "changed_inputs": 1, "lost_nonspace": 0, "gained_nonspace": 0,
        "gold_with_loss": 0, "newly_missed": 0,
    }


def test_partial_and_complete_losses_are_counted_separately():
    rows = [{"text": "Jan Vos", "spans": [{"begin": 0, "end": 3}, {"begin": 4, "end": 7}]}]
    before = [[[0, 7, "Name:Patient"]]]
    after = [[[0, 2, "Name:Patient"]]]
    assert compare(rows, before, after) == {
        "changed_inputs": 1, "lost_nonspace": 4, "gained_nonspace": 0,
        "gold_with_loss": 2, "newly_missed": 1,
    }
    with pytest.raises(ValueError):
        compare(rows, before, [])
