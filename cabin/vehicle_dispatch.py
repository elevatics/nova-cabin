"""Capability discovery and change events for the cabin simulator."""
from __future__ import annotations

import logging
import re
from copy import deepcopy


def value_schema(feature):
    if feature["choices"]:
        return {"type": "string", "enum": list(feature["choices"])}
    if feature["kind"] == "toggle":
        return {"type": "boolean"}
    if feature["action"]:
        return {"type": "number", "minimum": feature["min"], "maximum": feature["max"],
                "multipleOf": feature["step"]}
    v = feature["value"]
    return {"type": "null" if v is None else "boolean" if isinstance(v, bool)
            else "number" if isinstance(v, (float, int)) else "string", "readOnly": True}


class VehicleDispatch:
    """One catalog for reads, validated writes and subscriptions. No second vehicle state."""
    def __init__(self, snapshot, write):
        self.snapshot = snapshot
        self._write = write
        self._listeners = {}
        self._last = {}
        self.revision = 0

    def capabilities(self, domain):
        group = next(d for d in self.snapshot()["domains"] if d["name"].casefold() == domain.casefold())
        return [{**f, "schema": value_schema(f)} for f in group["features"]]

    async def write(self, action, value, *, from_model=False):
        return await self._write(action, value, from_model=from_model)

    def subscribe(self, domain, callback):
        panel = self.snapshot()
        group = next(d for d in panel["domains"] if d["name"] == domain)
        self.publish(panel)
        key = object()
        self._listeners[key] = (domain, callback)
        try:
            callback(self.revision, deepcopy(group))
        except Exception:
            del self._listeners[key]
            raise
        return lambda: self._listeners.pop(key, None)

    def publish(self, panel):
        changes = {d["name"]: d for d in panel["domains"] if self._last.get(d["name"]) != d}
        if changes:
            self.revision += 1
            self._last.update(deepcopy(changes))
        panel["revision"] = self.revision
        for name, callback in list(self._listeners.values()):
            if name in changes:
                try:
                    callback(self.revision, deepcopy(changes[name]))
                except Exception:
                    logging.getLogger(__name__).exception("Vehicle subscriber failed")

    @property
    def subscribed(self):
        return bool(self._listeners)


def normalize(text):
    s = " ".join(text.casefold().strip(" .?!,").replace(",", " ").split())
    s = re.sub(r"^(?:also |please |can you |could you |would you )+", "", s)
    return re.sub(r" (?:as well|please|too)$", "", s)


def aperture(text):
    s = normalize(text).replace("sun roof", "sunroof").replace("'s window", " window")
    m = re.fullmatch(r"(open|set|lower|raise|close|shut|vent|crack) (?:the )?"
                     r"(sunroof|driver window|passenger window)(?: (?:to |of |at )?(\d+)\s*(?:%|percent))?", s)
    if not m:
        return None
    verb, name, number = m.groups()
    if number is None:
        if verb == "set":
            return None
        position = 0 if verb in ("close", "shut", "raise") else 20 if verb in ("vent", "crack") else 100
    elif verb in ("open", "set", "lower"):
        position = int(number)
    else:
        return None
    return name.replace(" ", "_"), position


def clarification(text):
    s = normalize(text)
    if re.fullmatch(r"hold (?:on )?(?:the )?(?:both )?(?:side )?mirrors?", s):
        return "Do you want me to fold or extend the mirrors?"
    if re.fullmatch(r"(?:open|set|close|lower|raise) (?:the )?(?:sun ?roof|(?:driver|passenger) window) .+", s):
        request = aperture(s)
        if not request or request[1] > 100:
            if not re.search(r"\b(?:and|then)\b", s):
                return "What opening percentage should I use, from zero to one hundred?"
    return ""


def catalog_command(text, groups):
    """Exact catalog names only. Leave compound and conversational turns to the planner."""
    s = normalize(text)
    for group in groups:
        for f in group["features"]:
            action = f["action"]
            if not action:
                continue
            name = re.escape(f["name"].casefold())
            if f["kind"] == "toggle":
                m = re.fullmatch(r"(?:turn|switch) (on|off) (?:the )?" + name, s)
                if m:
                    return [(action, m[1] == "on")]
            m = re.fullmatch(r"(?:set|change|adjust) (?:the )?" + name + r" to (.+)", s)
            if not m:
                continue
            val = m[1]
            if val in f["choices"]:
                return [(action, val)]
            if f["kind"] == "toggle" and val in ("on", "off"):
                return [(action, val == "on")]
            suffix = {"%": r"(?:%|percent)", "°": r"(?:°|degrees?)", "°C": r"(?:°c|degrees? celsius)"}.get(f["unit"], "")
            number = re.fullmatch(r"(\d{1,3}(?:\.\d+)?)" + (r"(?:\s*" + suffix + ")?" if suffix else ""), val)
            if number and f["kind"] in ("step", "slider", "segments"):
                return [(action, float(number[1]) if "." in number[1] else int(number[1]))]
    return []


def status_request(text, groups):
    """Resolve only exact feature reads, including sensor-only domains."""
    m = re.fullmatch(r"(?:what is|what's|read|check|tell me) (?:the |my )?(.+)", normalize(text))
    if not m:
        return None
    if re.fullmatch(r"(?:fuel|gas|petrol) level and (?:my |the )?(?:(?:fuel|gas|petrol) )?range", m[1]):
        return "Fuel", ("Fuel level", "Fuel range")
    if m[1] in ("battery level", "battery percentage"):
        return "EV Battery", ("State of charge",)
    target = re.sub(r" (?:status|position|level)$", "", m[1])
    if m[1] in ("mirrors", "side mirrors", "both mirrors", "both side mirrors"):
        return "Side Mirror", ("Left mirror", "Right mirror")
    for group in groups:
        for f in group["features"]:
            if f["name"].casefold() in (m[1], target):
                return group["name"], (f["name"],)
    return None


def status_reply(result, names):
    features = {f["name"]: f for f in result.get("features", [])}
    phrases = []
    for name in names:
        f = features.get(name)
        if not f or f["value"] is None:
            return f"I can't verify the {name.lower()}."
        value = f["value"]
        if isinstance(value, bool):
            value = "on" if value else "off"
        unit = {"%": " percent", "°C": " degrees Celsius", "°": " degrees"}.get(f["unit"], f["unit"])
        phrases.append(f"{name} {value}{unit}.")
    return " ".join(phrases)
