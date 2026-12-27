"""Synthetic regressions for trusted-name masking through the public inference path."""

from copy import deepcopy
from functools import lru_cache
from itertools import combinations, pairwise, product
from threading import Lock
from types import SimpleNamespace

import pytest
from meddeid_core.models import Span

from meddeid.api import Deidentifier
from meddeid.language import resolve_language_profile
from meddeid.patient_names import _prioritize_patient, post_process_with_patient_names

PATIENT = "Name:Patient"
CAREGIVER = "Name:Caregiver"
PERSON = {"given_name": "Lotte", "family_name": "Peeters"}
OTHER = {"given_name": "Lars", "family_name": "Peeters"}
CONFLICT = "patient_caregiver_name_conflict"


def prediction(text, name, label=CAREGIVER):
    begin = text.index(name)
    return {
        "label": label,
        "begin": begin,
        "end": begin + len(name),
        "text": name,
        "category": label.partition(":")[0],
        "subtype": label.partition(":")[2] or None,
        "score": 0.99,
    }


@lru_cache
def profiles():
    return tuple(
        resolve_language_profile(code) for code in ("nl-BE", "nl-NL", "en-GB", "en-US")
    )


def engine(predictions):
    """Replace only neural predictions, retaining actual profiles and rendering."""
    instance = object.__new__(Deidentifier)
    instance.language_profiles = profiles()
    instance.language_profile = profiles()[0]
    instance._inference_lock = Lock()
    instance.runtime = SimpleNamespace(
        infer_windows=lambda windows: [], close=lambda: None
    )
    instance.pipeline = SimpleNamespace(
        prepare_document=lambda **doc: doc,
        prepare_state=lambda index, prepared: SimpleNamespace(windows=[]),
        apply_predictions=lambda state, values: None,
        decode_document=lambda state: SimpleNamespace(spans=deepcopy(predictions)),
    )
    instance.inference_provenance = lambda profile_id: {
        "contract_version": "meddeid.inference-provenance.v1",
        "software": {"name": "meddeid", "version": "test"},
        "model": {
            "name": "test",
            "version": "test",
            "bundle_sha256": "a" * 64,
            "resolved_revision": "test",
        },
        "language_profile": {"profile_id": profile_id},
    }
    return instance


def check_spans(result):
    previous = 0
    for span in result.spans:
        Span.model_validate(span)
        assert previous <= span["begin"] < span["end"] <= len(result.text)
        assert result.text[span["begin"] : span["end"]] == span["text"]
        previous = span["end"]


@pytest.mark.parametrize("language", ["nl-BE", "nl-NL", "en-GB", "en-US"])
@pytest.mark.parametrize("mode", ["full", "partial", "none", "split"])
@pytest.mark.parametrize(
    "name",
    [
        "Lotte Peeters",
        "Lotte Marie Peeters",
        "Lotte Marie Louise Peeters",
        "Lotte L. Peeters",
        "Lotte M. Peeters",
        "L. M. Peeters",
        "L.M.Peeters",
        "L Peeters",
        "L. Peeters",
        "L.M. Peeters",
        "L L Peeters",
        "Lotte M Peeters",
        "Peeters, Lotte",
        "Peeters Lotte M.",
        "Peeters, Lotte Marie",
        "Peeters,L.M.",
        "Peeters L. M.",
        "Peeters Lotte",
        "LOTTE MARIE PEETERS",
        "Lotte\tMarie\nPeeters",
        "Lotte\u00a0Peeters",
        "lotte m. peeters",
    ],
)
def test_full_patient_identity(language, mode, name):
    text = f"📎 {name} | 42"
    family = next(part for part in ("Peeters", "PEETERS", "peeters") if part in text)
    raw = []
    if mode == "full":
        raw = [prediction(text, name)]
    elif mode == "partial":
        raw = [prediction(text, family)]
    elif mode == "split":
        raw = [
            prediction(text, family),
            prediction(text, name.replace(family, "").strip(" ,"), "Name:Other"),
        ]
    result = engine(raw)(text, metadata={"patient": PERSON, "lang": language})
    check_spans(result)
    assert [(s["text"], s["label"]) for s in result.spans] == [(name, PATIENT)]
    assert (
        result.deid_text
        == result.render(categories=[PATIENT])
        == "📎 [Name:Patient] | 42"
    )
    assert result.warnings == []
    assert "score" not in result.spans[0]


@pytest.mark.parametrize(
    "given,family,text",
    [
        ("Lotte Marie", "Peeters", "Lotte Peeters"),
        ("Lotte Marie", "Peeters", "Peeters, Lotte M."),
        ("Lotte Marie", "Peeters", "L.M. Peeters"),
        ("L.", "Peeters", "L. Marie Peeters"),
        ("Lotte", "Peeters", "lotte marie peeters"),
        ("Lotte", "Peeters", "peeters, lotte marie"),
        ("Éloïse", "D'Hondt", "E\u0301loïse M. D’Hondt"),
        ("Anne-Marie", "Van den Berg", "van den BERG, Anne-Marie L."),
        ("Anne-Marie", "Van den Berg", "Anne‑Marie Élise Van  den Berg"),
        ("Alex", "De Wilde", "A. J. De Wilde"),
        ("Jan", "Janssens", "J.J. Janssens"),
        ("Jan", "Janssens", "Jan J. Janssens"),
    ],
)
def test_name_variants_with_incomplete_patient_metadata(given, family, text):
    result = engine([prediction(text, text)])(
        text, metadata={"patient": {"first_name": given, "last_name": family}}
    )
    check_spans(result)
    assert result.render(categories=PATIENT) == "[Name:Patient]"


@pytest.mark.parametrize(
    "text",
    [
        "Peeters",
        "Dr. Lars Peeters",
        "Dr. P. Peeters",
        "Lotte Janssens",
        "Lotte-Marie Peeters",
        "Lotte Peetersen",
        "Charlotte Peeters",
        "Lotte sprak met Peeters",
        "Lotte en Jan Peeters",
        "Lotte AND Jan Peeters",
        "Lotte | Peeters",
        "Lotte; Peeters",
        "Lotte\n\nPeeters",
        "Lotte: Peeters",
        "Lotte Dr. Peeters",
        "Lotte 17 Peeters",
        "Lotte Arts Peeters",
    ],
)
def test_never_override_caregiver_on_partial_or_unrelated_names(text):
    result = engine([prediction(text, text)])(text, metadata={"patient": PERSON})
    assert result.render(categories=[PATIENT]) == text
    assert result.warnings == []


@pytest.mark.parametrize(
    "patient", [None, {}, {"family_name": "Peeters"}, {"given_name": "Lotte"}]
)
def test_no_two_anchors_preserves_caregiver(patient):
    text = "Lotte Peeters"
    result = engine([prediction(text, text)])(text, metadata={"patient": patient})
    assert result.spans[0]["label"] == CAREGIVER
    assert result.render(categories=[PATIENT]) == text


@pytest.mark.parametrize("role", ["Lars Peeters", "Peeters, Lars", "Lars M. Peeters"])
@pytest.mark.parametrize("mode", ["full", "partial", "none"])
@pytest.mark.parametrize("order", ["patient_first", "caregiver_first"])
def test_known_namesake_with_the_same_first_initial(role, mode, order):
    patient = "Lotte Marie Peeters"
    parts = [patient, role] if order == "patient_first" else [role, patient]
    text = "\n".join(parts)
    raw = (
        [] if mode == "none" else [prediction(text, role if mode == "full" else "Lars")]
    )
    result = engine(raw)(text, metadata={"patient": PERSON, "caregivers": [OTHER]})
    check_spans(result)
    assert result.render(categories=[PATIENT]) == text.replace(
        patient, "[Name:Patient]"
    )
    assert result.render(categories=[CAREGIVER]) == text.replace(
        role, "[Name:Caregiver]"
    )
    assert result.warnings == []


@pytest.mark.parametrize(
    "mention,caregiver",
    [
        ("Lotte Marie Peeters", PERSON),
        ("Peeters, Lotte", PERSON),
        ("L. Peeters", OTHER),
        ("Peeters, L.M.", OTHER),
    ],
)
def test_conflicting_names_masked_once_per_mention_with_one_private_warning(
    mention, caregiver
):
    text = f"{mention} / {mention}"
    metadata = {"patient": PERSON, "caregivers": [caregiver, caregiver]}
    result = engine([prediction(text, mention)])(text, metadata=metadata)
    check_spans(result)
    assert result.render(categories=[PATIENT]) == "[Name:Patient] / [Name:Patient]"
    assert [w["code"] for w in result.warnings] == [CONFLICT]
    assert all(
        part not in str(result.warnings) for part in ["Lotte", "Lars", "Peeters"]
    )


def test_explicit_caregiver_assertion_conflicts_and_date_warning_survives():
    text = "Lotte Marie Peeters"
    metadata = {
        "patient": PERSON,
        "date_shift_days": 0,
        "known_values": [{"value": text, "label": CAREGIVER}],
    }
    result = engine([])(text, metadata=metadata)
    assert result.deid_text == "[Name:Patient]"
    assert {w["code"] for w in result.warnings} == {
        CONFLICT,
        "zero_date_shift_placeholder",
    }


def test_batch_metadata_cannot_bleed_between_records():
    text = "Lotte Marie Peeters"
    metadata = {"patient": PERSON, "caregivers": [PERSON]}
    before = deepcopy(metadata)
    results = engine([prediction(text, text)]).deidentify_many(
        [
            (text, metadata),
            (text, {"patient": OTHER}),
            (text, None),
            (text, {"patient": PERSON}),
        ]
    )
    assert [r.render(categories=[PATIENT]) for r in results] == [
        "[Name:Patient]",
        text,
        text,
        "[Name:Patient]",
    ]
    assert [len(r.warnings) for r in results] == [1, 0, 0, 0]
    assert metadata == before


def test_overextended_prediction_keeps_other_name_and_unrelated_id():
    text = "Lotte Marie Peeters / Lars Peeters | AB1234"
    raw = [
        prediction(text, text.split(" |")[0]),
        prediction(text, "AB1234", "ID:Patient"),
    ]
    result = engine(raw)(text, metadata={"patient": PERSON})
    check_spans(result)
    assert (
        result.render(categories=[PATIENT]) == "[Name:Patient] / Lars Peeters | AB1234"
    )
    assert "Lars" not in result.deid_text
    assert result.spans[-1]["label"] == "ID:Patient"
    assert result.spans[-1]["score"] == 0.99


@pytest.mark.parametrize(
    "suffix", ["Geboortedatum: 1990", "Age: 54", "Dr. Lars Peeters", "CONTACT: 123"]
)
def test_reversed_name_stops_at_next_field_or_person(suffix):
    text = f"Peeters, Lotte Marie {suffix}"
    result = engine([])(text, metadata={"patient": PERSON, "caregivers": [OTHER]})
    assert result.render(categories=[PATIENT]) == f"[Name:Patient] {suffix}"


@pytest.mark.parametrize("language", ["nl-BE", "en-GB"])
@pytest.mark.parametrize(
    "label",
    ["Organization:Other", "Address_Location:Other", "Name:Other", "Profession"],
)
def test_correct_non_name_model_errors(language, label):
    text = "Peeters, Lotte Marie"
    result = engine([prediction(text, text, label)])(
        text, metadata={"patient": PERSON, "lang": language}
    )
    check_spans(result)
    assert result.render(categories=[PATIENT]) == "[Name:Patient]"


def test_identical_surnames_on_separate_lines_without_caregiver_metadata():
    text = "Dr. Lars Peeters\nLotte Marie Peeters"
    result = engine([prediction(text, "Dr. Lars Peeters")])(
        text, metadata={"patient": PERSON}
    )
    check_spans(result)
    assert result.render(categories=[PATIENT]) == "Dr. Lars Peeters\n[Name:Patient]"
    assert result.warnings == []


def test_repeated_full_name_and_ambiguous_initial_in_same_note():
    text = "Lotte Peeters, Lotte Peeters en L. Peeters"
    result = engine([])(text, metadata={"patient": PERSON, "caregivers": [OTHER]})
    check_spans(result)
    assert (
        result.render(categories=[PATIENT])
        == "[Name:Patient], [Name:Patient] en [Name:Patient]"
    )
    assert [w["code"] for w in result.warnings] == [CONFLICT]


def test_preserve_unsure_surname_recovery_and_never_demote_patient_predictions():
    text = "Peeters / Lars Peeters"
    result = engine([prediction(text, "Lars Peeters", PATIENT)])(
        text, metadata={"patient": PERSON, "caregivers": [OTHER]}
    )
    check_spans(result)
    assert result.render(categories=[PATIENT]) == "[Name:Patient] / [Name:Patient]"


def test_existing_id_remains_protected_and_keeps_its_label():
    text = "Lotte M. Peeters"
    result = engine([prediction(text, "M.", "ID:Patient")])(
        text, metadata={"patient": PERSON}
    )
    check_spans(result)
    assert any(s["label"] == "ID:Patient" for s in result.spans)
    assert "Peeters" not in result.deid_text and "Lotte" not in result.deid_text


@pytest.mark.parametrize("selective", [True, False])
def test_http_single_and_batch_keep_conflict_warning_and_masking(selective):
    from fastapi.testclient import TestClient

    from meddeid.server import create_app

    name = "Peeters, Lotte Marie"
    instance = engine([prediction(name, name)])
    instance.model_info = lambda: {
        "contracts": {
            "language_profiles": [{"profile_id": "nl-BE"}],
            "default_language_profile": "nl-BE",
        },
    }
    doc = {"text": name, "metadata": {"patient": PERSON, "caregivers": [PERSON]}}
    if selective:
        doc["render"] = {"categories": [PATIENT]}
    with TestClient(create_app(engine=instance)) as client:
        single = client.post("/deidentify", json=doc)
        batch = client.post(
            "/deidentify-batch", json={"documents": [{"document_id": "example", **doc}]}
        )
        assert single.status_code == batch.status_code == 200
        for response in [single.json(), batch.json()["documents"][0]]:
            assert response["deid_text"] == "[Name:Patient]"
            assert [w["code"] for w in response["warnings"]] == [CONFLICT]
            assert "Peeters" not in str(response["warnings"])
            assert response["spans"][0]["label"] == PATIENT


@pytest.mark.parametrize(
    "given,text",
    [
        ("Jean-Pierre", "J.-P. Peeters"),
        ("Jean-Pierre", "Peeters, J.-P."),
        ("Éline", "E. Peeters"),
        ("Lotte", "Peeters,\nLotte Marie"),
    ],
)
def test_abbreviated_and_wrapped_names(given, text):
    result = engine([prediction(text, text)])(
        text, metadata={"patient": {"given_name": given, "family_name": "Peeters"}}
    )
    assert result.render(categories=PATIENT) == "[Name:Patient]"


def test_full_patient_name_wins_over_exact_caregiver_suffix():
    text = "Lotte Marie Peeters"
    result = engine([prediction(text, "Marie Peeters")])(
        text,
        metadata={
            "patient": PERSON,
            "caregivers": [{"given_name": "Marie", "family_name": "Peeters"}],
        },
    )
    assert result.render(categories=PATIENT) == "[Name:Patient]"
    assert [w["code"] for w in result.warnings] == [CONFLICT]


def test_accentless_initial_in_a_collision_remains_ambiguous():
    text = "E. Peeters"
    result = engine([prediction(text, text)])(
        text,
        metadata={
            "patient": {"given_name": "Éline", "family_name": "Peeters"},
            "caregivers": [{"given_name": "Els", "family_name": "Peeters"}],
        },
    )
    assert result.render(categories=PATIENT) == "[Name:Patient]"
    assert [w["code"] for w in result.warnings] == [CONFLICT]


@pytest.mark.parametrize("role", ["Lotte Claes", "Claes, Lotte", "Lotte J. Claes"])
@pytest.mark.parametrize("patient", ["Lotte Marie Peeters", "Peeters, Lotte Marie"])
@pytest.mark.parametrize("order", ["caregiver_first", "patient_first"])
def test_known_caregiver_shares_given_name_without_model_predictions(
    role, patient, order
):
    parts = [role, patient] if order == "caregiver_first" else [patient, role]
    text = "\n".join(parts)
    metadata = {
        "patient": PERSON,
        "caregivers": [{"given_name": "Lotte", "family_name": "Claes"}],
    }
    result = engine([])(text, metadata=metadata)
    check_spans(result)
    assert result.render(categories=PATIENT) == text.replace(patient, "[Name:Patient]")
    assert result.render(categories=CAREGIVER) == text.replace(role, "[Name:Caregiver]")
    assert result.warnings == []


@pytest.mark.parametrize("role", ["same_family", "ambiguous_initial", "same_given"])
def test_name_pair_matrix(role):
    # Exercise the real Dutch profile with no, partial, separate and overlong
    # model predictions. Keep the cross product local to avoid 5,760 test IDs.
    identities = [
        ("Lotte", "Lars", "Peeters"),
        ("Jan", "Joris", "De Vries"),
        ("Éline", "Els", "D'Hondt"),
        ("Jean-Marc", "Jacques", "Van den Berg"),
    ]
    for (first, other, family), middle, pattern, reverse, separator in product(
        identities,
        ["", " M.", " Marie", " Marie Anne"],
        ["{0} {1}", "{1}, {0}", "{1} {0}"],
        [True, False],
        ["\n", " / ", " en ", "; ", ", "],
    ):
        ambiguous = role == "ambiguous_initial"
        provider, surname = (
            (first, "Claes") if role == "same_given" else (other, family)
        )
        metadata = {
            "patient": {"given_name": first, "family_name": family},
            "caregivers": [{"given_name": provider, "family_name": surname}],
        }
        patient = pattern.format(
            (first[0] + "." if ambiguous else first) + middle, family
        )
        caregiver = pattern.format(provider, surname)
        pair = [patient, caregiver]
        text = separator.join(reversed(pair) if reverse else pair)
        for detections in ([], [caregiver], pair, [text]):
            raw = [prediction(text, value) for value in detections]
            spans, conflict = post_process_with_patient_names(
                profiles()[0], raw, text, metadata
            )
            assert [s["text"] for s in spans if s["label"] == PATIENT] == [patient], (
                text
            )
            assert conflict is ambiguous, text


def test_span_overlay_preserves_coverage_for_every_pair_of_boundaries():
    # Exhaustively move two disjoint predictions over two patient mentions.
    text = "xABCDEyFGHIJz"
    patients = [(1, 6), (7, 12)]
    protected = ("ID:Patient", "Contactdetails", "Date", "Age_Birthdate")
    for label in (
        CAREGIVER,
        PATIENT,
        "Name:Other",
        "Address_Location:Other",
        "Organization:Other",
        *protected,
    ):
        for a, b, c, d in combinations(range(len(text) + 1), 4):
            spans = [prediction(text, text[a:b], label), prediction(text, text[c:d])]
            result = _prioritize_patient(text, spans, patients)
            assert all(
                left["end"] <= right["begin"] for left, right in pairwise(result)
            )
            expected = [None] * len(text)
            for begin, end, kind in [(a, b, label), (c, d, CAREGIVER)]:
                expected[begin:end] = [kind] * (end - begin)
            for begin, end in patients:
                for pos in range(begin, end):
                    if expected[pos] not in protected:
                        expected[pos] = PATIENT
            actual = [None] * len(text)
            for span in result:
                begin, end = span["begin"], span["end"]
                assert span["text"] == text[begin:end] and begin < end
                actual[begin:end] = [span["label"]] * (end - begin)
            assert actual == expected


@pytest.mark.parametrize("language", ["nl-BE", "nl-NL", "en-GB", "en-US"])
@pytest.mark.parametrize("given", ["Lotte", "Lotte Marie", "L. M.", "L.M."])
@pytest.mark.parametrize(
    "before,known",
    [
        ("Dr. Lars Peeters, ", False),
        ("Peeters, Lars   ", True),
        ("Peeters, Lars\t", True),
    ],
)
def test_adjacent_people_do_not_exchange_surnames(language, given, before, known):
    name = given + " Peeters"
    text = before + name
    raw = [prediction(text, name)]
    metadata = {"lang": language, "patient": PERSON}
    if known:
        metadata["caregivers"] = [OTHER]
    result = engine(raw)(text, metadata=metadata)
    check_spans(result)
    assert result.render(categories=PATIENT).endswith("[Name:Patient]")
    assert (len(before), len(text), PATIENT) in [
        (s["begin"], s["end"], s["label"]) for s in result.spans
    ]
    assert not result.deid_text.endswith("Peeters")


def test_caregiver_hint_cannot_discard_the_end_of_an_unrelated_model_detection():
    text = "Peeters, Lars   M. K. De Wit"
    raw = [prediction(text, "M. K. De Wit")]
    result = engine(raw)(
        text, metadata={"lang": "en-GB", "patient": PERSON, "caregivers": [OTHER]}
    )
    check_spans(result)
    assert "De Wit" not in result.deid_text
    assert "De Wit" not in result.render(keep_original=["Date", "Organization"])


@pytest.mark.parametrize("gap", ["\n", "\r\n  ", " "])
@pytest.mark.parametrize("suffix", ["B9876", "9876"])
def test_name_correction_alongside_split_numeric_date_and_patient_identifier(
    gap, suffix
):
    from fastapi.testclient import TestClient

    from meddeid.server import create_app

    name = "L. M. Peeters"
    text = f"Peeters, Lars   {name}\nBiopsie 04/03/2025{gap}25B9876"
    raw = [
        prediction(text, name),
        prediction(text, "04/03/2025", "Date"),
        prediction(text, suffix, "ID:Patient"),
    ]
    instance = engine(raw)
    instance.model_info = lambda: {
        "contracts": {
            "language_profiles": [{"profile_id": "nl-BE"}],
            "default_language_profile": "nl-BE",
        }
    }
    doc = {
        "text": text,
        "metadata": {"patient": PERSON, "caregivers": [OTHER]},
        "render": {
            "keep_original": ["Date", "Organization"],
            "date_replacement": True,
            "age_replacement": True,
            "date_offset_override": 0,
        },
    }
    with TestClient(create_app(engine=instance)) as client:
        single = client.post("/deidentify", json=doc)
        batch = client.post(
            "/deidentify-batch", json={"documents": [{"document_id": "case", **doc}]}
        )
        assert single.status_code == batch.status_code == 200
        for row in (single.json(), batch.json()["documents"][0]):
            assert (
                row["deid_text"]
                == f"[Name:Caregiver]   [Name:Patient]\nBiopsie 04/03/2025{gap}[ID:Patient]"
            )
            assert row["spans"][-1]["text"] == "25B9876"


@pytest.mark.parametrize("language", ["nl-BE", "en-GB"])
@pytest.mark.parametrize("gap", ["\n", "\r\n", "\t", "   "])
@pytest.mark.parametrize(
    "people", [("Dr. Lars Peeters", "Lotte Claes"), ("Lotte Claes", "Lars Peeters")]
)
def test_separate_fields_do_not_form_a_fictitious_patient(language, gap, people):
    text = gap.join(people)
    raw = [prediction(text, person) for person in people]
    result = engine(raw)(text, metadata={"lang": language, "patient": PERSON})
    check_spans(result)
    assert result.render(categories=PATIENT) == text
    assert result.deid_text == f"[Name:Caregiver]{gap}[Name:Caregiver]"
