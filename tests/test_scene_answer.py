"""Structured scene answers: defensive parsing of a VLM reply into a summary and normalized boxes."""
from __future__ import annotations

import json

from cabin.vision.scene_answer import MAX_OBJECTS, parse_scene_answer
from cabin.vision.vlm import finish_structured
from cabin.guard.pii import Redactor


def test_valid_reply_keeps_summary_and_boxes() -> None:
    raw = json.dumps({"summary": "One person in front.", "objects": [
        {"label": "driver", "confidence": 0.93, "box": [0.1, 0.2, 0.5, 0.9]}]})
    assert parse_scene_answer(raw) == ("One person in front.", [
        {"label": "driver", "confidence": 0.93, "box": [0.1, 0.2, 0.5, 0.9]}])


def test_out_of_range_boxes_are_clamped_and_confidence_bounded() -> None:
    raw = json.dumps({"summary": "s", "objects": [
        {"label": "bag", "confidence": 7, "box": [-0.5, 0.2, 1.8, 0.9]}]})
    _, objs = parse_scene_answer(raw)
    assert objs == [{"label": "bag", "confidence": 1.0, "box": [0.0, 0.2, 1.0, 0.9]}]


def test_malformed_and_degenerate_boxes_are_dropped() -> None:
    raw = json.dumps({"summary": "s", "objects": [
        {"label": "a", "confidence": 0.5, "box": [0.1, 0.1]},
        {"label": "b", "confidence": 0.5, "box": [0.5, 0.5, 0.5, 0.9]},
        {"label": "c", "confidence": 0.5, "box": [0.9, 0.1, 0.2, 0.8]},
        {"label": "d", "confidence": 0.5, "box": ["x", 0, 1, 1]},
        {"label": "e", "confidence": 0.5, "box": [True, 0, 1, 1]},
        "nope",
        {"label": "ok", "confidence": 0.4, "box": [0.2, 0.2, 0.6, 0.6]},
    ]})
    _, objs = parse_scene_answer(raw)
    assert [o["label"] for o in objs] == ["ok"]


def test_objects_are_capped() -> None:
    items = [{"label": f"o{i}", "confidence": 0.5, "box": [0.1, 0.1, 0.4, 0.4]} for i in range(40)]
    _, objs = parse_scene_answer(json.dumps({"summary": "s", "objects": items}))
    assert len(objs) == MAX_OBJECTS


def test_plain_text_survives_but_broken_json_stays_private() -> None:
    assert parse_scene_answer("Yes, one person.") == ("Yes, one person.", [])
    assert parse_scene_answer('{"summary": "cut off", "objects": [') == ("", [])
    assert parse_scene_answer("[1, 2]") == ("", [])
    assert parse_scene_answer("") == ("", [])


def test_fenced_json_is_accepted() -> None:
    raw = '```json\n{"summary": "x", "objects": []}\n```'
    assert parse_scene_answer(raw) == ("x", [])


def test_finish_structured_publishes_the_summary_and_sanitizes_labels() -> None:
    published: list[tuple[str, dict]] = []

    class Bus:
        def publish(self, topic, payload):
            published.append((topic, payload))

    raw = json.dumps({"summary": "A  person\nsits.", "objects": [
        {"label": "<think>x</think>person", "confidence": 0.9, "box": [0.1, 0.1, 0.5, 0.5]}]})
    out = finish_structured("free", raw, Redactor(), Bus(), redact=False)
    assert out["summary"] == "A person sits."
    assert out["objects"][0]["label"] == "person"
    assert published == [("vlm.answer", {"question_id": "free", "label": "A person sits."})]


def test_missing_summary_is_derived_from_labels_and_empty_object_stays_empty() -> None:
    raw = json.dumps({"objects": [
        {"label": "driver", "confidence": 0.9, "box": [0.1, 0.1, 0.5, 0.5]},
        {"label": "bag", "confidence": 0.9, "box": [0.5, 0.5, 0.9, 0.9]},
        {"label": "bag", "confidence": 0.8, "box": [0.2, 0.5, 0.4, 0.9]}]})
    out = finish_structured("free", raw, Redactor(), None, redact=False)
    assert out["summary"] == "Seen: driver, bag" and len(out["objects"]) == 3
    assert finish_structured("free", "{}", Redactor(), None, redact=False) == {"summary": "", "objects": []}


def test_partial_scene_recovers_only_complete_boxes():
    raw = '{"objects":[{"box":[0.2,0.3,0.6,0.8],"label":"person","confidence":0.9},{"label":"cu'
    out = finish_structured("free", raw, Redactor(), None, redact=False)
    assert out["summary"] == "Seen: person"
    assert len(out["objects"]) == 1
