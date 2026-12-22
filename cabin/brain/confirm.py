"""Only acknowledge completed, unambiguous actions with authoritative results."""
import re


def confirmation(name, args, result, text=""):
    if not isinstance(result, dict) or result.get("ok") is False or any(
        result.get(k) for k in ("blocked", "error", "stale", "already_done", "truncated")
    ):
        return ""
    if re.search(r"\b(and|then|also|why|explain|compare)\b", text, re.I):
        return ""
    if name in ("gmail_draft_create", "gmail_draft_update") and result.get("id"):
        return {"draft_saved": "Draft saved. Nothing sent.",
                "draft_updated": "Draft updated. Nothing sent."}.get(result.get("status"), "")
    if result.get("status") == "done" and result.get("id"):
        return {("tasks_create", "tasks"): "Task created.",
                ("calendar_event_create", "calendar"): "Calendar event created."}.get(
                    (name, result.get("service")), "")
    if name == "vss_set_feature" and result.get("simulated") and result.get("action") == args.get("action"):
        action, value = result.get("action"), result.get("value")
        if action and value is not None and not result.get("status"):
            spoken = ("on" if value else "off") if isinstance(value, bool) else str(value)
            return f"{action.replace('_', ' ').capitalize()} {spoken}."
    if name == "vehicle_status" and re.fullmatch(
            r"(?:what(?:'s| is) (?:the |my )?|check (?:the |my )?)?(?:car |vehicle )?battery(?: level| percentage| status)?[?.!]*",
            text.strip(), re.I):
        level = result.get("battery_pct")
        if type(level) in (float, int) and 0 <= level <= 100:
            return f"Battery at {level:.0f} percent."
    return ""
