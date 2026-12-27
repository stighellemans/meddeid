"""Reconcile trusted patient identity with name detections in the inference API."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

from meddeid_core.language import LanguageProfile

Span = dict[str, Any]
Bounds = tuple[int, int]
NAME_CONFLICT = "patient_caregiver_name_conflict"

# Keep offsets in the original text. Never cache a pattern containing a patient's name.
_WORD = re.compile(r"[\w\u0300-\u036f]+(?:[-'’‐‑][\w\u0300-\u036f]+)*")
_TRANSLATION = str.maketrans({"’": "'", "‐": "-", "‑": "-"})
_BOUNDARIES = frozenset(
    "en of met door bij voor naar van de het arts dr dokter prof professor patiënt "  # noqa: SIM905
    "patient huisarts naam datum geboortedatum leeftijd geslacht adres telefoon "
    "and or with by from to the doctor md rn name date birth dob age sex address "
    "et ou par avec du le la médecin docteur".split()
)


@dataclass(frozen=True)
class _Word:
    begin: int
    end: int
    key: str
    upper: bool


def _words(text: str) -> list[_Word]:
    words = []
    for match in _WORD.finditer(text):
        value = unicodedata.normalize("NFC", match.group()).translate(_TRANSLATION)
        end = match.end()
        if len(value) == 1 and value.isalpha() and text.startswith(".", end):
            end += 1
        words.append(_Word(match.start(), end, value.casefold(), value[0].isupper()))
    return words


def _parts(value: str) -> tuple[str, ...]:
    if not isinstance(value, str):
        return ()
    return tuple(word.key for word in _words(value))


def _given_matches(actual: str, expected: str) -> bool:
    if actual == expected:
        return True
    if len(actual) != 1 and len(expected) != 1:
        return False
    # Initials are often printed without the accent on the full name.
    return (
        unicodedata.normalize("NFD", actual[0])[0]
        == unicodedata.normalize("NFD", expected[0])[0]
    )


def _joined(text: str, left: _Word, right: _Word, *, reverse: bool = False) -> bool:
    gap = text[left.end : right.begin]
    if reverse and gap.strip() == ",":
        return gap.count("\n") <= 1
    if gap.isspace():
        return gap.count("\n") <= 1
    # A.B.Surname and J.-P. Surname.
    return text[left.end - 1] == "." and (
        not gap or (gap in {"-", "‑", "‐"} and len(right.key) == 1)
    )


def _middle(word: _Word, given: tuple[str, ...], *, in_name: bool) -> bool:
    if word.key in given[1:]:
        return True
    return (
        (word.upper or len(word.key) == 1 or in_name)
        and word.key not in _BOUNDARIES
        and all(c.isalpha() or c in "-'" for c in word.key)
    )


def _starts_name(
    text: str,
    words: list[_Word],
    index: int,
    given: tuple[str, ...],
    family: tuple[str, ...],
    limit: int,
) -> bool:
    """Check for a competing given-first mention before claiming a reversed name."""
    if not _given_matches(words[index].key, given[0]):
        return False
    for pos in range(index + 1, min(len(words), index + limit + 2)):
        if not _joined(text, words[pos - 1], words[pos]):
            break
        if words[pos].key == family[0]:
            end = pos + len(family)
            if tuple(w.key for w in words[pos:end]) != family:
                return False
            # Repeated "Surname, Given   Surname, Given" columns.
            return not (
                end < len(words)
                and text[words[end - 1].end : words[end].begin].strip() == ","
                and _given_matches(words[end].key, given[0])
            )
        if not _middle(words[pos], given, in_name=False):
            break
    return False


def _field_break(gap: str) -> bool:
    return gap.isspace() and (len(gap) > 1 or gap in {"\r", "\n", "\t"})


def _matches(
    text: str,
    words: list[_Word],
    given: tuple[str, ...],
    family: tuple[str, ...],
    caregivers: set[str],
    name_bounds: set[Bounds],
) -> tuple[list[Bounds], list[Bounds]]:
    """Use each complete family name once, in either name order."""
    patients: list[Bounds] = []
    providers: list[Bounds] = []
    limit = max(3, len(given) - 1)
    available = 0
    for i, first in enumerate(words):
        if i < available or first.key != family[0]:
            continue
        j = i + len(family)
        if tuple(w.key for w in words[i:j]) != family:
            continue
        if not all(_joined(text, words[k - 1], words[k]) for k in range(i + 1, j)):
            continue
        last = words[j - 1]
        reverse = (
            j < len(words)
            and _joined(text, last, words[j], reverse=True)
            and (_given_matches(words[j].key, given[0]) or words[j].key in caregivers)
        )

        # Given [Middle ...] Family. Look past a matching initial in case it
        # is itself a middle initial ("Jan J. Janssens" or "J.J. Janssens").
        start = None
        provider_suffix = False
        for k in range(i - 1, max(available - 1, i - limit - 2), -1):
            word = words[k]
            if not _joined(text, word, words[k + 1]) or word.key == family[0]:
                break
            gap = text[word.end : words[k + 1].begin]
            if _field_break(gap):
                if reverse and ("\n" in gap or "," in text[last.end : words[j].begin]):
                    break
                # Two independently detected, multiword names in separate
                # fields must not be joined by an inferred middle name.
                if (
                    k > available
                    and k + 1 < i
                    and (words[k - 1].begin, word.end) in name_bounds
                    and (words[k + 1].begin, last.end) in name_bounds
                ):
                    break
            if _given_matches(word.key, given[0]):
                if start is None or len(start.key) == 1 or len(word.key) > 1:
                    start = word
                if len(word.key) > 1:
                    break
            elif word.key in caregivers:
                # A known caregiver can also match the patient's middle and
                # family names. Keep looking for a complete patient identity.
                provider_suffix = True
                start = word
            # Trust lowercase middle words only within a detected name.
            if not _middle(
                word,
                given,
                in_name=not word.upper
                and any(
                    (words[m].begin, last.end) in name_bounds
                    for m in range(max(available, i - limit - 1), k)
                ),
            ):
                break

        if start is not None:
            bounds = (start.begin, last.end)
            observed = start.key
            available = j
        else:
            # Family[,] Given [Middle ...]. Never extend into the next line.
            if not reverse:
                continue
            word = words[j]
            # A surname at the end of one person's row cannot supply the
            # family name for a second person in the next row or column.
            gap = text[last.end : word.begin]
            if (
                _field_break(gap)
                and i > available
                and _middle(words[i - 1], (), in_name=False)
                and text[words[i - 1].end : first.begin] in {" ", "\u00a0"}
            ):
                continue
            # In "Dr. X Family, Given Family", the first family name
            # belongs to the doctor, even if the doctor is not in metadata.
            if (i > available or "\n" in text[last.end : word.begin]) and _starts_name(
                text, words, j, given, family, limit
            ):
                continue
            observed = word.key
            available = j + 1
            for following in words[j + 1 : j + 1 + limit]:
                if (
                    not _joined(text, word, following)
                    or "\n" in text[word.end : following.begin]
                ):
                    break
                if following.key in {family[0], given[0]} or _starts_name(
                    text, words, available, given, family, limit
                ):
                    break
                if (
                    following.key in caregivers
                    and available + 1 < len(words)
                    and words[available + 1].key == family[0]
                ):
                    break
                if not _middle(
                    following,
                    given,
                    in_name=(first.begin, following.end) in name_bounds,
                ):
                    break
                if text.startswith(":", following.end):
                    break
                word = following
                available += 1
            bounds = (first.begin, word.end)

        if _given_matches(observed, given[0]):
            patients.append(bounds)
        if provider_suffix or any(
            _given_matches(observed, name) for name in caregivers
        ):
            providers.append(bounds)
    return patients, providers


def _span(text: str, begin: int, end: int, label: str) -> Span:
    category, _, subtype = label.partition(":")
    return {
        "begin": begin,
        "end": end,
        "text": text[begin:end],
        "label": label,
        "category": category,
        "subtype": subtype or None,
    }


def _prioritize_patient(
    text: str, spans: list[Span], matches: list[Bounds]
) -> list[Span]:
    """Overlay full identities without dropping tails or disturbing IDs, contact and dates."""
    # The profiles already return sorted disjoint spans. Split only where required.
    output: list[Span] = []
    remaining = list(reversed(spans))
    for begin, end in sorted(matches):
        while remaining and remaining[-1]["end"] <= begin:
            output.append(remaining.pop())
        if output and output[-1]["end"] > begin:
            begin = output[-1]["end"]
        while remaining and remaining[-1]["begin"] < end:
            span = remaining.pop()
            left, right, label = span["begin"], span["end"], span["label"]
            if label.partition(":")[0] in {
                "ID",
                "Contactdetails",
                "Date",
                "Age_Birthdate",
            } or (label == "Name:Patient" and left <= begin and right >= end):
                if begin < left:
                    output.append(_span(text, begin, left, "Name:Patient"))
                output.append(span)
                begin = right
                continue
            if left < begin:
                tail_end = left + len(text[left:begin].rstrip())
                if tail_end > left:
                    output.append(_span(text, left, tail_end, label))
            if right > end:
                tail_start = right - len(text[end:right].lstrip())
                if tail_start < right:
                    remaining.append(_span(text, tail_start, right, label))
        if begin < end:
            output.append(_span(text, begin, end, "Name:Patient"))
    return output + remaining[::-1]


def _retains_detections(text: str, original: list[Span], proposed: list[Span]) -> bool:
    """Check coverage after a caregiver hint, allowing a name to split at whitespace."""
    index = 0
    for old in original:
        cursor = old["begin"]
        while cursor < old["end"]:
            while index < len(proposed) and proposed[index]["end"] <= cursor:
                index += 1
            if index == len(proposed):
                return False
            new = proposed[index]
            if new["begin"] > cursor and not text[cursor : new["begin"]].isspace():
                return False
            if old["label"] != new["label"] and not (
                old["label"].partition(":")[0] == "Name"
                and new["label"] == "Name:Caregiver"
                and old.get("origin") != "known_value"
            ):
                return False
            cursor = new["end"]
    return True


def post_process_with_patient_names(
    profile: LanguageProfile,
    predictions: list[Span],
    text: str,
    metadata: dict[str, Any],
) -> tuple[list[Span], bool]:
    """Apply the profile and return a document-local patient/caregiver conflict flag."""
    patient = metadata.get("patient", {})
    given = _parts(patient.get("given_name", ""))
    family = _parts(patient.get("family_name", ""))
    if (
        not given
        or not family
        or not any(len(part) > 1 for part in family)
        or not all(
            c.isalpha() or c in "-'" for part in (given[0], *family) for c in part
        )
    ):
        return profile.post_process_spans(predictions, text, metadata), False

    caregivers = set()
    other_families = set()
    for person in metadata.get("caregivers", []):
        names = _parts(person.get("given_name", ""))
        surname = _parts(person.get("family_name", ""))
        if not names or not surname:
            continue
        if surname == family:
            caregivers.add(names[0])
        elif names[0] == given[0] and any(len(part) > 1 for part in surname):
            other_families.add(surname)

    name_bounds = {
        (s["begin"], s["end"])
        for s in predictions
        if s["label"].partition(":")[0] == "Name"
    }
    words = _words(text)
    matches, providers = _matches(text, words, given, family, caregivers, name_bounds)
    # A shared given name can also prevent the profile from recognizing the
    # rest of a known caregiver's name. Require their complete surname too.
    for surname in sorted(other_families):
        same_first, _ = _matches(text, words, given, surname, set(), name_bounds)
        providers.extend(same_first)
    conflict = False
    # Seed unambiguous providers first so surname-only recovery cannot claim
    # a different caregiver with the same surname. Never demote a model patient.
    seeds = []
    for begin, end in providers:
        if any(left < end and begin < right for left, right in matches):
            conflict = True
        elif not any(
            span["begin"] < end
            and begin < span["end"]
            and span["label"] not in {"Name", "Name:Caregiver"}
            for span in predictions
        ):
            seeds.append(_span(text, begin, end, "Name:Caregiver"))

    spans = profile.post_process_spans(predictions, text, metadata)
    if seeds:
        # Some profiles discard the shorter of two overlapping predictions.
        # Compare with normal post-processing only for shared-name caregivers.
        proposed = profile.post_process_spans([*predictions, *seeds], text, metadata)
        if _retains_detections(text, spans, proposed):
            spans = proposed
    if not matches:
        return spans, False
    claimed = {
        _parts(entry["value"])
        for entry in (metadata.get("known_values") or ())
        if entry["label"] == "Name:Caregiver"
    }
    if claimed:
        for begin, end in matches:
            if _parts(text[begin:end]) in claimed or any(
                span.get("origin") == "known_value"
                and span["label"] == "Name:Caregiver"
                and span["begin"] <= begin
                and span["end"] >= end
                for span in spans
            ):
                conflict = True
                break
    return _prioritize_patient(text, spans, matches), conflict
