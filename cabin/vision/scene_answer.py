"""Structured scene answers: a summary plus normalized object boxes, parsed defensively from a VLM reply."""
from __future__ import annotations

import json
import math
import re
from typing import Any

MAX_OBJECTS = 12
MAX_LABEL_CHARS = 32
MIN_BOX_SIDE = 0.01

SCENE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {"type": "string", "maxLength": 160},
        "objects": {
            "type": "array",
            "maxItems": MAX_OBJECTS,
            "items": {
                "type": "object",
                "properties": {
                    "label": {"type": "string", "maxLength": MAX_LABEL_CHARS},
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    "box": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                },
                "required": ["label", "confidence", "box"],
            },
        },
    },
    "required": ["summary", "objects"],
}

STRUCTURED_SUFFIX = (
    " Reply with JSON only: {\"summary\": short answer, \"objects\": [{\"label\": name, \"confidence\": 0..1, "
    "\"box\": [xmin, ymin, xmax, ymax]}]}. Boxes are fractions of the image width and height in 0..1. "
    "List the people and items you refer to; use an empty list if none."
)

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def _num(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def _clean_object(item: Any) -> dict | None:
    if not isinstance(item, dict):
        return None
    box = item.get("box")
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    vals = [_num(v) for v in box]
    if any(v is None for v in vals):
        return None
    x0, y0, x1, y1 = (min(1.0, max(0.0, v)) for v in vals)  # type: ignore[arg-type]
    if x1 - x0 < MIN_BOX_SIDE or y1 - y0 < MIN_BOX_SIDE:
        return None
    label = " ".join(str(item.get("label") or "").split())[:MAX_LABEL_CHARS] or "object"
    conf = _num(item.get("confidence"))
    return {"label": label, "confidence": 0.0 if conf is None else min(1.0, max(0.0, conf)),
            "box": [x0, y0, x1, y1]}


def parse_scene_answer(raw: str) -> tuple[str, list[dict]]:
    """``(summary, objects)`` from a reply; plain text becomes the summary with no boxes. Never raises."""
    text = (raw or "").strip()
    try:
        data = json.loads(_FENCE.sub("", text))
    except (ValueError, TypeError):
        if not text.startswith(("{", "[", "```")):
            return text, []
        # A token limit can cut the final detection short. Decode only complete records.
        raw = _FENCE.sub("", text)
        start = re.match(r'\s*\{\s*(?:"summary"\s*:\s*"(?:[^"\\]|\\.)*"\s*,\s*)?"objects"\s*:\s*\[\s*', raw)
        records = []
        if start:
            rest = raw[start.end():]
            while rest.startswith("{") and len(records) < MAX_OBJECTS:
                try:
                    item, end = json.JSONDecoder().raw_decode(rest)
                except ValueError:
                    break
                records.append(item)
                rest = rest[end:].lstrip()
                if not rest.startswith(","):
                    break
                rest = rest[1:].lstrip()
        data = {"objects": records}
    if not isinstance(data, dict):
        return "", []
    summary = " ".join(str(data.get("summary") or "").split())
    items = data.get("objects")
    objects: list[dict] = []
    if isinstance(items, list):
        for item in items:
            obj = _clean_object(item)
            if obj is not None:
                objects.append(obj)
            if len(objects) >= MAX_OBJECTS:
                break
    return summary, objects
