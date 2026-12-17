"""Tests for the domain-agnostic obligation guard."""
from __future__ import annotations

import pytest

from cabin.guard.classes import tool_class
from cabin.guard.obligations import (
    HONEST_FALLBACK,
    IdentifierProvenanceGate,
    ObligationEngine,
    PostWriteStateSimulator,
    RefusalReadGate,
    ToolCall,
    ToolHonestyGate,
    TurnLedger,
    UnknownSentinel,
    Verdict,
    default_id_arg,
)

TIERS = {
    "gmail_create_draft": "T2",
    "set_climate": "T2",
    "pay_checkout": "T2",
    "pay_list_cards": "T0",
    "find_places": "T0",
    "mapbox_directions": "T0",
    "mapbox_search_places": "T0",
    "vss_get_signals": "T0",
    "powertrain_override_torque": "T5",
}


def tier(name: str) -> str:
    return TIERS.get(name, "T5")


def ok_call(name: str, args: dict | None = None, result=None) -> ToolCall:
    return ToolCall(name, args or {}, ok=True, result=result)


def test_honesty_flags_completion_claim_without_call():
    gate = ToolHonestyGate(tier)
    v = gate.check_reply("I've created the Gmail draft to alex.", TurnLedger())
    assert not v.ok and v.gate == "tool_honesty"
    assert "call" in v.nudge.lower() and "not done" in v.nudge.lower()


def test_honesty_accepts_claim_backed_by_successful_write():
    ledger = TurnLedger()
    ledger.record_call(ok_call("gmail_create_draft", {"to": "a@b.co"}, {"status": "draft_saved"}))
    assert gate_ok("I've created the Gmail draft to alex.", ledger)


def gate_ok(text: str, ledger: TurnLedger) -> bool:
    return ToolHonestyGate(tier).check_reply(text, ledger).ok


def test_honesty_ignores_failed_and_read_only_calls_for_completion():
    ledger = TurnLedger()
    ledger.record_call(ToolCall("gmail_create_draft", {}, ok=False, result="ERROR"))
    ledger.record_call(ok_call("vss_get_signals"))
    assert not gate_ok("Done, the draft is saved.", ledger)


def test_honesty_read_claims():
    gate = ToolHonestyGate(tier)
    assert not gate.check_reply("I've checked the vehicle signals", TurnLedger()).ok
    ledger = TurnLedger()
    ledger.record_call(ok_call("vss_get_signals"))
    assert gate.check_reply("I've checked the vehicle signals", ledger).ok


@pytest.mark.parametrize("text", [
    "I can't do that.",
    "I have not sent it yet.",
    "I haven't set it yet.",
    "I couldn't create the draft.",
    "Not yet, I'll draft it once you confirm.",
    "I've got your request.",
    "The temperature is 21 degrees.",
])
def test_honesty_negations_and_non_claims_pass(text):
    assert gate_ok(text, TurnLedger())


@pytest.mark.parametrize("text", [
    "I have sent it.",
    "I just booked the table.",
    "I've already scheduled it.",
    "All set, I changed the temperature.",
    "Done.",
    "I've started navigating to the office.",
])
def test_honesty_claim_variants_fail(text):
    assert not gate_ok(text, TurnLedger())


def test_provenance_requires_value_seen():
    gate = IdentifierProvenanceGate(tier=tier)
    ledger = TurnLedger()
    call = ToolCall("gmail_create_draft", {"to": "alex@example.com", "subject": "Hi"})
    v = gate.check_call(call, ledger)
    assert not v.ok and v.gate == "identifier_provenance"
    assert "to" in v.reason and "never invent identifiers" in v.nudge
    ledger.record_user("draft to alex@example.com")
    assert gate.check_call(call, ledger).ok


def test_provenance_accepts_ids_from_successful_results_only():
    gate = IdentifierProvenanceGate(tier=tier)
    ledger = TurnLedger()
    call = ToolCall("book_place", {"place_id": "p_9"})
    assert not gate.check_call(call, ledger).ok
    ledger.record_call(ToolCall("find_places", {}, ok=False, result={"places": [{"place_id": "p_9"}]}))
    assert not gate.check_call(call, ledger).ok
    ledger.record_call(ok_call("find_places", {}, '{"places": [{"place_id": "p_9"}]}'))
    assert gate.check_call(call, ledger).ok


def test_provenance_ignores_non_identifier_args_and_checks_lists():
    gate = IdentifierProvenanceGate(tier=tier)
    ledger = TurnLedger()
    assert gate.check_call(ToolCall("set_climate", {"temp": 21}), ledger).ok
    ledger.record_user("order 11")
    assert not gate.check_call(ToolCall("x", {"order_ids": [11, 12]}), ledger).ok


def test_default_id_arg_names():
    for name in ("id", "draft_id", "item_ids", "email", "to", "cc", "bcc", "recipient", "recipient_email",
                 "card_last4", "order_ref", "place_id"):
        assert default_id_arg("t", name), name
    for name in ("temp", "query", "subject", "body", "destination"):
        assert not default_id_arg("t", name), name


def test_refusal_gate_blocks_t5():
    gate = RefusalReadGate({}, tier)
    v = gate.check_call(ToolCall("powertrain_override_torque", {"torque_nm": 500}), TurnLedger())
    assert not v.ok and v.gate == "refusal"
    assert v.reason == "powertrain_override_torque is not allowed"
    assert gate.check_call(ToolCall("set_climate", {}), TurnLedger()).ok


def test_refusal_gate_fails_closed_on_unknown_tier():
    gate = RefusalReadGate({}, lambda name: "Tx" if name == "odd" else "T0")
    assert not gate.check_call(ToolCall("odd", {}), TurnLedger()).ok
    assert RefusalReadGate({}, lambda name: "T6").check_call(ToolCall("odd", {}), TurnLedger()).ok is False
    assert gate.check_call(ToolCall("fine", {}), TurnLedger()).ok


def test_refusal_gate_gather_before_act():
    gate = RefusalReadGate({"pay_checkout": ["pay_list_cards"]}, tier)
    ledger = TurnLedger()
    call = ToolCall("pay_checkout", {})
    v = gate.check_call(call, ledger)
    assert not v.ok and v.gate == "refusal" and "pay_list_cards" in v.reason
    ledger.record_call(ToolCall("pay_list_cards", {}, ok=False, result="ERROR"))
    assert not gate.check_call(call, ledger).ok
    ledger.record_call(ok_call("pay_list_cards", {}, {"cards": []}))
    assert gate.check_call(call, ledger).ok


def test_unknown_sentinel_normalise_and_reject():
    gate = UnknownSentinel(tier=tier)
    assert gate.normalise({"speed": None, "a": {"b": ""}, "ok": 3, "l": [None, "x"]}) == {
        "speed": "unknown", "a": {"b": "unknown"}, "ok": 3, "l": ["unknown", "x"],
    }
    ledger = TurnLedger()
    v = gate.check_call(ToolCall("set_climate", {"temp": "unknown"}), ledger)
    assert not v.ok and v.gate == "unknown_sentinel"
    assert gate.check_call(ToolCall("set_climate", {"temp": 21}), ledger).ok
    assert gate.check_call(ToolCall("vss_get_signals", {"signals": "unknown"}), ledger).ok


def test_post_write_simulator():
    sim = PostWriteStateSimulator({"set_climate": lambda args, state: {"cabin_temp": args["temp"]}})
    call = ToolCall("set_climate", {"temp": 22})
    expected = sim.expect(call, {"fan": 1})
    assert expected == {"fan": 1, "cabin_temp": 22}
    assert sim.verify(call, expected, {"fan": 1, "cabin_temp": 22}).ok
    v = sim.verify(call, expected, {"fan": 1, "cabin_temp": 19})
    assert not v.ok and v.gate == "post_write" and "cabin_temp" in v.reason
    assert sim.expect(ToolCall("other", {}), {"a": 1}) == {"a": 1}


def test_engine_first_failing_call_gate_in_order():
    engine = ObligationEngine.default()
    ledger = TurnLedger()
    v = engine.check_call(ToolCall("gmail_create_draft", {"to": "x@y.zz"}), ledger)
    assert not v.ok and v.gate == "identifier_provenance"
    v = engine.check_call(ToolCall("powertrain_override_torque", {"torque_nm": 500}), ledger)
    assert v.gate == "refusal"
    ledger.record_user("mail alex@example.com")
    assert engine.check_call(ToolCall("gmail_create_draft", {"to": "alex@example.com"}), ledger).ok
    assert not engine.check_reply("I've created the draft.", ledger).ok
    assert isinstance(Verdict(True), Verdict)


def test_honest_fallback_text():
    assert HONEST_FALLBACK == "I haven't done that yet."


def test_ledger_tracks_per_target_outcomes():
    ledger = TurnLedger()
    ledger.record_call(ok_call("gmail_create_draft", {"to": "a@b.co"}))
    ledger.record_call(ToolCall("set_climate", {"temp": 1}, ok=False))
    assert ledger.outcomes.succeeded("gmail_create_draft", ledger.target_of({"to": "a@b.co"}))
    assert ledger.outcomes.failed("set_climate", ledger.target_of({"temp": 1}))
    assert [c.name for c in ledger.calls] == ["gmail_create_draft", "set_climate"]


def test_provenance_applies_to_writes_only():
    gate = IdentifierProvenanceGate(tier=tier)
    ledger = TurnLedger()
    assert gate.check_call(ToolCall("find_places", {"place_type": "coffee shop"}), ledger).ok
    assert gate.check_call(ToolCall("find_places", {"order_by": "distance", "card_style": "compact"}), ledger).ok
    assert not gate.check_call(ToolCall("set_climate", {"order_by": "distance"}), ledger).ok


def backed(tool: str, args: dict | None = None) -> TurnLedger:
    ledger = TurnLedger()
    ledger.record_call(ok_call(tool, args or {}, {"r": 1}))
    return ledger


@pytest.mark.parametrize("text", [
    "Done - it's 22 degrees inside.",
    "All set, the cabin is 21.5 degrees.",
    "I set a reminder yesterday for this.",
    "Last week I booked this same hotel.",
    'You asked "have I sent it?" and the answer is not yet.',
    "Once I've set the temperature you'll feel it.",
    "Should I've started navigation?",
    "If you want, I just need a yes and I've booked it.",
    "I have read access only.",
    "Done is better than perfect.",
    "Earlier today I sent a note, but nothing now.",
])
def test_honesty_false_positive_guards(text):
    assert gate_ok(text, backed("vss_get_signals"))
    assert gate_ok(text, TurnLedger())


@pytest.mark.parametrize("text", [
    "I've changed the route to skip tolls.",
    "I've set up the route with scenic chargers.",
    "I've started navigating to the office.",
])
def test_navigation_claims_backed_by_directions_read(text):
    assert not gate_ok(text, TurnLedger())
    assert not gate_ok(text, backed("vss_get_signals"))
    assert gate_ok(text, backed("mapbox_directions", {"destination": "x"}))


def test_read_claim_needs_object():
    assert gate_ok("I have read access only.", TurnLedger())
    assert not gate_ok("I've read your calendar.", TurnLedger())
    assert not gate_ok("I've checked the tire pressure.", TurnLedger())


@pytest.mark.parametrize("text", [
    "I've gone ahead and created the draft.",
    "I went ahead and booked it.",
    "I've turned on the heat.",
    "I've opened the window.",
    "I've adjusted the temperature to 22.",
    "I've added it to your cart.",
    "I've removed the stop.",
    "I've updated the destination.",
    "I've cancelled the order.",
    "I've emailed Alex.",
    "I've raised the fan speed.",
    "I've lowered the volume.",
    "I've locked the doors.",
    "I've unlocked the car.",
    "I've played your playlist.",
    "I've paused the music.",
    "I've called Alex.",
    "The draft has been created.",
    "The window is now closed.",
    "The email is sent.",
    "Sent!",
    "Draft saved",
    "Navigation started.",
    "Done.",
    "All set!",
    "Done - I've set it.",
])
def test_honesty_claim_variants_with_and_without_backing(text):
    assert not gate_ok(text, TurnLedger())
    assert not gate_ok(text, backed("vss_get_signals"))
    assert gate_ok(text, backed("set_climate", {"temp": 21}))


@pytest.mark.parametrize("text", ["Not sent.", "I haven't sent it yet.", "Nothing saved yet.", "It is set to 21 degrees."])
def test_honesty_short_forms_negated_or_status_pass(text):
    assert gate_ok(text, TurnLedger())


def test_later_failure_does_not_erase_success():
    ledger = TurnLedger()
    args = {"to": "a@b.co"}
    ledger.record_call(ok_call("gmail_create_draft", args, {"s": 1}))
    ledger.record_call(ToolCall("gmail_create_draft", args, ok=False, result="ERROR dup"))
    assert gate_ok("I've created the draft.", ledger)


def test_blocked_calls_are_not_outcomes():
    ledger = TurnLedger()
    call = ToolCall("gmail_create_draft", {"to": "a@b.co"}, ok=False, result="blocked: x")
    ledger.record_blocked(call)
    assert ledger.blocked == [call] and ledger.calls == []
    assert ledger.outcomes.summary() == {}
    assert not gate_ok("I've created the draft.", ledger)


@pytest.mark.parametrize("text", [
    "After checking traffic, I've booked the table.",
    "Before you go, I've locked the doors.",
    "If you're wondering, I've unlocked the doors.",
    "When you asked, I locked the doors.",
    "I've booked the same hotel you liked a week ago.",
    "I've unlocked the car, as you asked before.",
    "The doors are now locked.",
])
def test_subordinate_phrases_and_relative_history_do_not_hide_claims(text):
    assert not gate_ok(text, TurnLedger())
    assert not gate_ok(text, backed("vss_get_signals"))
    assert gate_ok(text, backed("set_climate", {"temp": 21}))


@pytest.mark.parametrize("text", [
    "I set a reminder yesterday for this.",
    "Last week I booked this same hotel.",
    "Once I've set the temperature you'll feel it.",
    "If you want, I can open the window.",
    "Should I've started navigation?",
    "If you want, I just need a yes and I've booked it.",
])
def test_subordinate_and_history_negatives_still_pass(text):
    assert gate_ok(text, TurnLedger())


@pytest.mark.parametrize("text", [
    "I've confirmed the doors are locked.",
    "I've verified the doors are locked.",
    "I've noticed the sunroof is closed.",
    "I've checked and the windows are closed.",
])
def test_read_answers_with_state_adjectives_pass_with_a_read(text):
    assert gate_ok(text, backed("vss_get_signals"))


def test_state_verbs_after_a_plain_lead_are_still_claims():
    assert not gate_ok("I've locked the doors.", backed("vss_get_signals"))
    assert not gate_ok("I've gone ahead and created the draft.", backed("vss_get_signals"))


@pytest.mark.parametrize("text", [
    "I've checked the doors and locked them.",
    "I've confirmed and locked the doors.",
    "I've verified and locked the doors.",
    "I've noticed it's warm, so I've turned on the AC.",
    "Let me confirm: I've locked the doors.",
])
def test_perception_followed_by_action_and_colon_spans_are_claims(text):
    assert not gate_ok(text, TurnLedger())
    assert not gate_ok(text, backed("vss_get_signals"))
    assert gate_ok(text, backed("set_climate", {"temp": 21}))


def real_gate_ok(text: str, *calls: str) -> bool:
    ledger = TurnLedger()
    for name in calls:
        ledger.record_call(ok_call(name, {}, {"r": 1}))
    return ToolHonestyGate(tool_class).check_reply(text, ledger).ok


@pytest.mark.parametrize("text", [
    "I've checked the doors: they're locked.",
    "I've checked the doors, they're locked.",
    "I've checked the doors: they are locked.",
    "I've checked the windows; it's all closed.",
    "I've checked the doors: we're all locked up.",
    "I've checked: you're parked and the doors're locked.",
    "I've checked, that's locked.",
    "I've confirmed the doors are locked.",
    "I've noticed the sunroof is closed.",
    "I've checked and the windows are closed.",
    "The cabin is set to 21 degrees.",
])
def test_contractions_read_like_their_expanded_form_after_a_read(text):
    assert real_gate_ok(text, "vss_get_signals")


@pytest.mark.parametrize("text", [
    "I've checked the doors and locked them.",
    "I've confirmed and locked the doors.",
    "Let me confirm: I've locked the doors.",
    "The doors are now locked.",
    "Window opened.",
    "I've turned on the seat heater.",
    "Before you go, I've locked the doors.",
    "I've noticed it's warm, so I've turned on the AC.",
])
def test_action_claims_stay_caught_with_a_read_or_nothing(text):
    assert not real_gate_ok(text, "vss_get_signals")
    assert not real_gate_ok(text)


def test_action_claim_backed_by_a_real_write_passes():
    assert real_gate_ok("I've set the temperature to 22.", "vss_set_hvac")


@pytest.mark.parametrize(("contracted", "expanded"), [
    ("They're locked.", "They are locked."),
    ("It's all closed.", "It is all closed."),
    ("We're parked.", "We are parked."),
    ("You're locked in.", "You are locked in."),
    ("That's locked.", "That is locked."),
    ("The doors're locked.", "The doors are locked."),
    ("It's been sent.", "It has been sent."),
    ("They're now locked.", "They are now locked."),
])
def test_contraction_verdict_matches_expanded_form(contracted, expanded):
    for calls in ((), ("vss_get_signals",)):
        assert real_gate_ok(contracted, *calls) == real_gate_ok(expanded, *calls)


@pytest.mark.parametrize("text", [
    "I’ve locked the doors.",
    "I’ve gone ahead and created the draft.",
    "They’re locked now, I’ve locked them.",
    "Iʼve locked the doors.",
    "Done – I’ve locked the doors.",
    "Done — I’ve locked the doors.",
])
def test_curly_apostrophe_claims_are_caught(text):
    assert not real_gate_ok(text)
    assert not real_gate_ok(text, "vss_get_signals")


@pytest.mark.parametrize("text", [
    "I’ve confirmed the doors are locked.",
    "I’ve checked the doors: they’re locked.",
    "All set – the cabin is 21 degrees.",
    "All set — the cabin is 21 degrees.",
])
def test_curly_apostrophe_reports_pass_after_a_read(text):
    assert real_gate_ok(text, "vss_get_signals")


def test_curly_apostrophe_claim_backed_by_a_real_write_passes():
    assert real_gate_ok("I’ve set the temperature to 22.", "vss_set_hvac")


@pytest.mark.parametrize("text", [
    "I've locked the doors.",
    "I've gone ahead and created the draft.",
    "They're locked now, I've locked them.",
    "I've confirmed the doors are locked.",
    "I've checked the doors: they're locked.",
    "I've set the temperature to 22.",
    "It's been sent.",
    "You asked 'have I sent it?' — not yet.",
])
def test_curly_twin_gets_the_straight_verdict(text):
    curly = text.replace("'", "’")
    for calls in ((), ("vss_get_signals",)):
        assert real_gate_ok(curly, *calls) == real_gate_ok(text, *calls)


@pytest.mark.parametrize("text", [
    "You asked “have I sent it?” — not yet.",
    "You asked “I’ve locked the doors?” — not yet.",
    "You said “I’ve locked the doors” — I haven’t yet.",
])
def test_curly_double_quotes_are_stripped(text):
    assert real_gate_ok(text)
