"""Payment: wallet, checkout card, DriveAuth ladder (simulated), intercepts and ledger."""
from __future__ import annotations

import asyncio
import functools
import json
import logging
import re
import stat
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cabin.config import Settings
from cabin.payment import Payment, spoken_digits
from cabin.services.driveauth_bridge import VerifierBridge
from cabin.wallet import Wallet

PAN_LIKE = re.compile(r"\d{13,19}")


def arun(fn):
    """Run an async test body on a fresh loop (no pytest-asyncio in the venv)."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return asyncio.run(fn(*args, **kwargs))
    return wrapper


def cart(total: float = 8.5, place_id: str = "p_blue") -> dict:
    return {"lines": [{"item_id": "i1", "name": "Latte", "qty": 2, "unit_price": total / 2, "options": {}}],
            "total": total, "currency": "USD", "place": {"id": place_id, "name": "Blue Bottle"}}


class FakeTools:
    def __init__(self):
        self.schemas, self.methods, self.captions = [], {}, {}

    def extend(self, schemas, methods, captions=None):
        self.schemas.extend(schemas)
        self.methods.update(methods)
        self.captions.update(captions or {})


class FakeVehicle:
    lat, lon = 37.78, -122.42


class FakeEngine:
    def __init__(self, sim: bool = True, **raw):
        self.cfg = Settings(raw={"PAY_SIM_STEP_S": "0.01", **raw})
        self.sim = sim
        self.state = "idle"
        self.events: list[tuple[str, object]] = []
        self.spoken: list[str] = []
        self.action_handlers, self.intercepts, self.system_extra = {}, [], []
        self.tools = FakeTools()
        self.vehicle = FakeVehicle()
        self.last_card = None

    def emit(self, key, value):
        self.events.append((key, value))

    def _set_state(self, s, caption=None):
        self.state = s

    async def _speak_loop(self, q):
        while (item := await q.get()) is not None:
            self.spoken.append(item)

    def cards(self):
        return [v for k, v in self.events if k == "card" and v]


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("NOVA_CABIN_DATA", str(tmp_path))
    return tmp_path


def make(home, **raw):
    eng = FakeEngine(**raw)
    pay = Payment(eng)
    pay.install()
    return eng, pay


def seed_known(pay, place_id: str = "p_blue") -> None:
    """A prior captured order makes the merchant a known beneficiary, so DriveAuth does not ask for a code."""
    pay.ledger.upsert_transaction("tx_seed", state="captured", occupant_id="driver1", payer_id="driver1",
                                  merchant_id=place_id, provider="nova-cabin", total_minor=100, currency="USD",
                                  tier="T2_STRONG", snapshot={})


async def settle(pay, stage: str = "otp", timeout: float = 5.0):
    async def wait():
        while pay.co is None or pay.co.stage != stage:
            await asyncio.sleep(0.01)
    await asyncio.wait_for(wait(), timeout)


async def wait_task(pay):
    co = pay.co
    if co is not None and co.task is not None:
        await asyncio.wait_for(asyncio.shield(co.task), 10)


# wallet --------------------------------------------------------------------------
def test_wallet_round_trip_and_encryption(home):
    w = Wallet(home)
    assert [c.label for c in w.cards()] == ["Visa ••4242", "Mastercard ••5555"]
    assert w.default().brand == "Visa"
    raw = w.path.read_bytes()
    assert b"4242" not in raw and b"Visa" not in raw
    assert stat.S_IMODE(w.key_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(w.path.stat().st_mode) == 0o600
    w.add("amex", "0005", "01/30")
    w2 = Wallet(home)
    assert [c.last4 for c in w2.cards()] == ["4242", "5555", "0005"]
    assert w2.by_brand("master card").last4 == "5555"
    assert all(c.token.startswith("tok_") for c in w2.cards())


def test_wallet_refuses_full_numbers(home):
    w = Wallet(home)
    with pytest.raises(ValueError):
        w.add("visa", "4111111111111111", "01/30")


# tool + checkout card --------------------------------------------------------------
@arun
async def test_list_cards_tool_and_registration(home):
    eng, pay = make(home)
    assert eng.payment is pay
    assert "pay_list_cards" in eng.tools.methods
    result, card, nav = await eng.tools.methods["pay_list_cards"]()
    assert [c["last4"] for c in result["cards"]] == ["4242", "5555"]
    assert card["kind"] == "wallet" and nav is None
    assert set(eng.action_handlers) == {"approve_voice", "approve_face", "swap_card", "cancel", "drive_there"}


@arun
async def test_begin_builds_checkout_card(home):
    eng, pay = make(home)
    out = await pay.begin(cart())
    assert out["status"] == "awaiting_approval" and out["card"] == "Visa ••4242"
    card = eng.cards()[-1]
    assert card["kind"] == "checkout"
    assert [a["key"] for a in card["actions"]] == ["approve_voice", "approve_face", "swap_card", "cancel"]
    texts = " | ".join(r["label"] + " " + r["value"] for r in card["rows"])
    assert "2 × Latte" in texts and "$8.50" in texts and "Visa ••4242" in texts
    assert any("checkout" in line.lower() for line in eng.system_extra)
    snap = [v for k, v in eng.events if k == "checkout"][-1]
    assert snap["stage"] == "review" and snap["card"]["last4"] == "4242" and snap["otp_pending"] is False
    assert eng.spoken and "8" in eng.spoken[0]


@arun
async def test_begin_rejects_empty_cart(home):
    eng, pay = make(home)
    out = await pay.begin({"lines": [], "total": 0, "currency": "USD", "place": {"id": "x", "name": "X"}})
    assert out["status"] == "empty_cart" and pay.co is None and not eng.system_extra


# ladder ----------------------------------------------------------------------------
@arun
async def test_voice_accept_captures_and_writes_ledger(home):
    eng, pay = make(home)
    seed_known(pay)
    await pay.begin(cart(4.0))
    assert await pay.intercept("approve") is True
    await wait_task(pay)
    assert pay.co is None and not any("waiting for the driver's approval" in s for s in eng.system_extra)
    assert eng.cards()[-1]["kind"] == "receipt"
    entries = pay.ledger.entries()
    assert [e.kind for e in entries] == ["authorised", "captured"]
    assert entries[-1].payload["total_minor"] == 400
    assert pay.ledger.verify() == 2
    assert any("Paid" in s for s in eng.spoken)


@arun
async def test_voice_fails_then_face_accepts(home):
    _eng, pay = make(home, PAY_SIM_VOICE="impostor", PAY_SIM_FACE="accept")
    seed_known(pay)
    await pay.begin(cart(4.0))
    await pay.intercept("approve")
    await wait_task(pay)
    assert pay.co is None
    assert pay.ledger.entries()[-1].kind == "captured"
    assert "face" in pay.ledger.entries()[-1].payload["rule"]


@arun
async def test_face_action_skips_voice(home):
    eng, pay = make(home, PAY_SIM_VOICE="accept", PAY_SIM_FACE="accept")
    seed_known(pay)
    await pay.begin(cart(4.0))
    await eng.action_handlers["approve_face"]({})
    await wait_task(pay)
    assert pay.ledger.entries()[-1].payload["method"] == "face"


@arun
async def test_rejected_returns_to_review_then_locks(home):
    eng, pay = make(home, PAY_SIM_VOICE="impostor", PAY_SIM_FACE="impostor")
    seed_known(pay)
    await pay.begin(cart(4.0))
    await pay.intercept("approve")
    await wait_task(pay)
    assert pay.co is not None and pay.co.stage == "review" and pay.co.attempts == 1
    assert eng.cards()[-1]["actions"][0]["key"] == "approve_voice"
    assert pay.ledger.entries() == []
    for _ in range(2):
        await pay.intercept("approve")
        await wait_task(pay)
    assert pay.co is None and not any("waiting for the driver's approval" in s for s in eng.system_extra)
    assert any("Too many" in s for s in eng.spoken)


@arun
async def test_otp_step_up_with_spoken_digits(home):
    eng, pay = make(home)
    await pay.begin(cart(400.0, place_id="p_new"))
    await pay.intercept("approve")
    await settle(pay)
    assert pay.co.stage == "otp"
    snap = [v for k, v in eng.events if k == "checkout"][-1]
    assert snap["otp_pending"] is True
    code = pay.co.phone_note
    assert len(code) == 6
    wrong = "".join(str((int(d) + 1) % 10) for d in code)
    assert await pay.intercept(" ".join(wrong)) is True
    assert pay.co.confirming and pay.co.otp.attempts_left == 3       # read back first: no attempt used yet
    assert any("I heard" in t for t in eng.spoken)
    assert await pay.intercept("yes") is True
    assert pay.co.stage == "otp" and pay.co.otp.attempts_left == 2
    assert await pay.intercept("12") is True            # partial: kept, no attempt used
    assert pay.co.heard == "12" and pay.co.otp.attempts_left == 2
    assert await pay.intercept("what's the weather") is True   # nothing reaches the model while a code is awaited
    assert pay.co.stage == "otp" and pay.co.otp.attempts_left == 2
    mis = {"0": "o", "1": "won", "2": "do", "3": "tree", "4": "for", "5": "fire", "6": "sick",
           "7": "sound", "8": "egg", "9": "night"}
    assert await pay.intercept("it is " + " ".join(mis[d] for d in code[:3])) is True   # short: re-prompt
    assert pay.co.otp.attempts_left == 2
    words = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six",
             "7": "seven", "8": "eight", "9": "nine"}
    assert await pay.intercept(" ".join(words[d] for d in code)) is True
    assert pay.co.confirming and pay.co.heard == code
    assert await pay.intercept("yes") is True
    await wait_task(pay)
    assert pay.co is None
    assert pay.ledger.entries()[-1].kind == "captured"


@arun
async def test_otp_lockout_declines(home):
    _eng, pay = make(home)
    await pay.begin(cart(400.0, place_id="p_new"))
    await pay.intercept("approve")
    await settle(pay)
    code = pay.co.phone_note
    wrong = "".join(str((int(d) + 1) % 10) for d in code)
    for _ in range(3):
        await pay.intercept(wrong)
        await pay.intercept("yes")
    await wait_task(pay)
    assert pay.co is not None and pay.co.attempts == 1 and pay.ledger.entries() == []


# intercepts -------------------------------------------------------------------------
@arun
async def test_intercepts_ignored_without_checkout(home):
    _eng, pay = make(home)
    for phrase in ("approve", "cancel", "pay with my Mastercard", "1 2 3 4"):
        assert await pay.intercept(phrase) is False


@arun
async def test_swap_card_by_brand_and_other(home):
    eng, pay = make(home)
    await pay.begin(cart())
    assert await pay.intercept("pay with my Mastercard") is True
    assert pay._active_card().last4 == "5555"
    assert "Mastercard ••5555" in eng.cards()[-1]["subtitle"]
    assert await pay.intercept("use my other card") is True
    assert pay._active_card().last4 == "4242"
    assert await pay.intercept("use my visa") is True
    assert pay._active_card().last4 == "4242"
    await eng.action_handlers["swap_card"]({})
    assert pay._active_card().last4 == "5555"


@arun
async def test_cancel_phrase_and_action(home):
    eng, pay = make(home)
    await pay.begin(cart())
    assert await pay.intercept("Cancel.") is True
    assert pay.co is None and not any("waiting for the driver's approval" in s for s in eng.system_extra)
    assert eng.cards()[-1]["title"] == "Checkout cancelled"
    await pay.begin(cart())
    await eng.action_handlers["cancel"]({})
    assert pay.co is None
    assert pay.ledger.entries() == []


@arun
async def test_unrelated_speech_reaches_the_model(home):
    _eng, pay = make(home)
    await pay.begin(cart())
    assert await pay.intercept("what's the weather in Reno") is False
    assert await pay.intercept("how many calories in a latte") is False


def test_spoken_digit_parsing():
    assert spoken_digits("four two seven one") == "4271"
    assert spoken_digits("4 2 7 1 8 oh") == "427180"
    assert spoken_digits("my code is 4271") is None
    assert spoken_digits("hello") is None


def test_spoken_digits_lenient_repairs_misheard_code():
    assert spoken_digits("Fire one three sound egg do.", lenient=True) == "513782"
    assert spoken_digits("zero five summer five eight one", lenient=True) == "057581"
    assert spoken_digits("It is five six four zero two nine.", lenient=True) == "564029"
    assert spoken_digits("the code is 4 2 7 1 8 oh", lenient=True) == "427180"
    assert spoken_digits("sevon tree nein", lenient=True) == "739"
    assert spoken_digits("cancel that", lenient=True) is None


# secrets hygiene -----------------------------------------------------------------------
@arun
async def test_no_pan_in_state_or_logs(home, caplog):
    caplog.set_level(logging.DEBUG)
    eng, pay = make(home)
    seed_known(pay)
    await pay.begin(cart(4.0))
    await pay.intercept("approve")
    await wait_task(pay)
    blob = json.dumps([[k, v] for k, v in eng.events], default=str) + json.dumps(eng.spoken)
    blob += "\n".join(r.getMessage() for r in caplog.records)
    blob += json.dumps([e.payload for e in pay.ledger.entries()])
    assert not PAN_LIKE.search(blob)
    assert "tok_" not in blob


def test_bridge_does_not_fall_back_to_sim_without_devices(home, monkeypatch):
    from driveos.biometrics import factory
    monkeypatch.setattr(factory, "build_voice_first", lambda cfg, **kw: (None, "no enrollment"))
    monkeypatch.setattr(factory, "build_face_first", lambda cfg, **kw: None)
    b = VerifierBridge(home, simulated=False, step_s=0.01)
    b._build()
    assert b.simulated is False and b._sim is None and b.unavailable


@arun
async def test_code_spoken_in_pieces_and_corrected_before_it_counts(home):
    _eng, pay = make(home)
    await pay.begin(cart(400.0, place_id="p_new"))
    await pay.intercept("approve")
    await settle(pay)
    code = pay.co.phone_note
    await pay.intercept(" ".join(code[:2]))                    # first pause: two digits
    await pay.intercept(" ".join(code[2:]))                    # the rest arrives separately
    assert pay.co.confirming and pay.co.heard == code
    assert await pay.intercept("no") is True                   # "no" here is a correction, not a cancel
    assert pay.co is not None and pay.co.heard == "" and pay.co.otp.attempts_left == 3
    await pay.intercept(" ".join(code))
    await pay.intercept("yes")
    await wait_task(pay)
    assert pay.co is None and pay.ledger.entries()[-1].kind == "captured"


@arun
async def test_too_many_digits_start_over_without_using_an_attempt(home):
    _eng, pay = make(home)
    await pay.begin(cart(400.0, place_id="p_new"))
    await pay.intercept("approve")
    await settle(pay)
    await pay.intercept("1 2 3 4 5 6 7 8")
    assert pay.co.heard == "" and not pay.co.confirming and pay.co.otp.attempts_left == 3


def test_spoken_digits_number_words():
    assert spoken_digits("forty eight twenty one", lenient=True) == "4821"
    assert spoken_digits("double five triple seven", lenient=True) == "55777"
    assert spoken_digits("nine one one oh", lenient=True) == "9110"
    assert spoken_digits("forty eight") is None                  # only while a code is awaited


def test_real_pi_transcripts_parse():
    """Heard on the Pi during a live OTP step; each one failed before."""
    from cabin.payment import is_redo, is_yes
    code = "249826"
    for heard in ("two four nine eight, two, six.", "Hey, it is two four nine eight two six",
                  "Here I'm going to say from the start it is two four nine eight two six"):
        assert spoken_digits(heard, lenient=True) == code
    assert spoken_digits("eight five eight two zero one. I think we went. There was last one.", lenient=True) == "858201"
    assert spoken_digits("Two full mine", lenient=True) == "249"
    for heard in ("Yes, confirmed.", "is confirmed", "Yes. I think it's a general as well as possible. Yes."):
        assert is_yes(heard) and not is_redo(heard)
    assert is_redo("no, that's wrong") and not is_yes("no, that's wrong")


@arun
async def test_repeating_the_code_confirms_it(home):
    _eng, pay = make(home)
    await pay.begin(cart(400.0, place_id="p_new"))
    await pay.intercept("approve")
    await settle(pay)
    code = pay.co.phone_note
    await pay.intercept(" ".join(code))
    await pay.intercept("it is " + " ".join(code))          # said again instead of "yes"
    await wait_task(pay)
    assert pay.co is None and pay.ledger.entries()[-1].kind == "captured"


@arun
async def test_paid_receipt_shows_route_map_under_navigate_button_not_the_camera(home):
    import asyncio
    from types import SimpleNamespace

    eng, pay = make(home, PAY_SIM_VOICE="accept", PAY_SIM_FACE="accept")

    class Maps:
        async def route(self, a, b):
            return SimpleNamespace(coords=[a, b])

        async def render(self, **kw):
            assert [p[2] for p in kw["pins"]] == ["car", "dest"] and kw["route"]
            return "file:///tmp/route.png"
    eng.tools.maps = Maps()
    seed_known(pay)
    c = cart(4.0)
    c["place"].update(lat=10.82, lon=78.69)
    await pay.begin(c)
    await eng.action_handlers["approve_face"]({})
    await wait_task(pay)
    receipt = eng.cards()[-1]
    assert receipt["kind"] == "receipt" and receipt["hero"] is None              # no camera preview
    assert receipt["actions"][0]["key"] == "drive_there"
    await asyncio.wait_for(pay._map_task, 2)
    assert eng.cards()[-1]["below"]["source"] == "file:///tmp/route.png"
    assert "drive_there" in eng.action_handlers


def test_payment_line_on_a_real_engine_is_spoken_and_stays_out_of_the_history(brain, home):
    from respond_rig import ScriptedLLM, said, text
    from respond_rig import run as rig_run
    rig = brain(llm=ScriptedLLM([text("All good.")]), PAY_SIM_STEP_S="0.01")
    eng = rig.eng
    eng.tools.extend = lambda *a, **k: None
    pay = Payment(eng)
    pay.install()

    async def go():
        await rig.ready()
        await pay.begin(cart(8.5, place_id="p_real_engine"))
        assert eng.state == "idle" and rig.messages == []
        await pay.intercept("cancel")
        await rig.turn("thanks")
    rig_run(go())
    spoken = said(rig)
    assert "Blue Bottle" in spoken[0] and "cancelled" in spoken[1] and spoken[-1] == "All good."
    assert all("Blue Bottle" not in str(m) for m in rig.llm.seen[0])


# replies, amounts and wording heard on the Pi --------------------------------------
def test_drive_replies_accept_natural_phrasing():
    from cabin.payment import drive_reply
    for said_ in ("Yes, of course.", "yes please", "Yeah sure", "Sure, take me there", "of course",
                  "yes go ahead", "Okay let's go", "yes", "Hey Nova, yes drive there"):
        assert drive_reply(said_) == "yes", said_
    for said_ in ("no", "No, not now thanks.", "nope", "not now", "no thanks", "don't", "nah, later",
                  "yes but not now"):
        assert drive_reply(said_) == "no", said_
    for said_ in ("what are the temples nearby", "add a coffee", ""):
        assert drive_reply(said_) is None, said_


def test_rupees_are_spoken_as_rupees_and_paise():
    from cabin.payment import money_words
    assert money_words(74.39, "INR") == "74 rupees 39 paise"
    assert money_words(50.0, "INR") == "50 rupees"
    assert money_words(1.01, "INR") == "1 rupee 1 paisa"
    assert money_words(4.0, "USD") == "4 dollars"


def inr_cart(total: float) -> dict:
    return {"lines": [{"item_id": "i1", "name": "Lime soda", "qty": 1, "unit_price": total, "options": {}}],
            "total": total, "currency": "INR", "place": {"id": "p_kitchen", "name": "Sample Kitchen"}}


@arun
async def test_an_order_under_the_card_minimum_never_opens_a_checkout(home):
    eng, pay = make(home)
    res = await pay.begin(inr_cart(38.64))
    assert res["status"] == "below_minimum" and pay.co is None
    assert "₹50" in res["message"] and "38.64" in res["message"]
    assert not [c for c in eng.cards() if c.get("kind") == "checkout"]
    res = await pay.begin(inr_cart(74.39))
    assert res["status"] == "awaiting_approval" and pay.co is not None


def two_sodas() -> dict:
    return {"lines": [{"item_id": "s", "name": "Lime soda", "qty": 2, "unit_price": 36.8, "options": {}}],
            "total": 77.28, "currency": "INR", "place": {"id": "p_kitchen", "name": "Sample Kitchen"}}


def _now():
    import datetime as dt
    return dt.datetime.now().astimezone()


@arun
async def test_order_status_before_any_order(home):
    _eng, pay = make(home)
    line = pay.status_line(_now())
    assert line.startswith("Order status") and "no checkout is open" in line
    assert "app started at" in line and "no longer exist" in line   # carts from a resumed conversation
    assert "paid" not in line.split(":", 1)[1].split(".")[0]


@arun
async def test_order_status_names_the_paid_order_with_its_items(home):
    _eng, pay = make(home)
    pay.known_merchant = lambda _id: True
    seed_known(pay, "p_kitchen")
    await pay.begin(two_sodas())
    assert "a checkout for ₹77.28 at Sample Kitchen is open" in pay.status_line(_now())
    await pay.intercept("approve")
    await wait_task(pay)
    line = pay.status_line(_now())
    assert "no checkout is open" in line
    assert "Sample Kitchen" in line and "2x Lime soda" in line and "₹77.28" in line and "paid" in line


@arun
async def test_order_status_survives_a_restart(home):
    _eng, pay = make(home)
    pay.known_merchant = lambda _id: True
    seed_known(pay, "p_kitchen")
    await pay.begin(two_sodas())
    await pay.intercept("approve")
    await wait_task(pay)
    _eng2, pay2 = make(home)                                # the app restarts; the ledger is on disk
    line = pay2.status_line(_now())
    assert "2x Lime soda" in line and "Sample Kitchen" in line and "no longer exist" in line


def test_the_order_status_is_in_the_system_message(brain, home):
    from respond_rig import ScriptedLLM, text
    rig = brain(llm=ScriptedLLM([text("x")]))
    rig.eng.payment = type("P", (), {"status_line": lambda self, now: "Order status: STATUS-PROBE."})()
    assert "Order status: STATUS-PROBE." in rig.eng._system()["content"]


@arun
async def test_no_face_in_view_is_not_called_a_mismatch(home):
    from types import SimpleNamespace
    eng, pay = make(home)
    seed_known(pay)
    await pay.begin(cart(4.0))
    seen = SimpleNamespace(status="NoFaceDetected", available=True)
    verifier = SimpleNamespace(seam=SimpleNamespace(face=SimpleNamespace(last=seen)))

    async def no_face(co, method):
        co.verifier = verifier
        return SimpleNamespace(success=False, detail="Face didn't match"), "", True
    pay._run_verifier = no_face
    await pay._verify(pay.co, "face")
    assert pay.co.detail.startswith("I couldn't see your face")
    seen.status = "Failure"
    await pay._verify(pay.co, "face")
    assert pay.co.detail == "Face didn't match"


@arun
async def test_paying_refreshes_the_shop_line_the_model_reads(home):
    eng, pay = make(home)
    refreshed = []

    class Shop:
        def clear(self):
            refreshed.append("cleared")
    eng.shop = Shop()
    eng.commerce = type("C", (), {"refresh_summary": lambda self: refreshed.append("summary")})()
    seed_known(pay)
    await pay.begin(cart(4.0))
    await pay.intercept("approve")
    await wait_task(pay)
    assert refreshed == ["cleared", "summary"]                 # a stale "cart at ..." line read as unpaid


def test_an_active_route_is_in_the_system_message(brain, home):
    from types import SimpleNamespace

    from respond_rig import ScriptedLLM, text
    rig = brain(llm=ScriptedLLM([text("x")]))
    eng = rig.eng
    eng.nav = SimpleNamespace(agent=SimpleNamespace(active=True, dest=SimpleNamespace(name="Example Diner")))
    assert "Navigation is active to Example Diner" in eng._system()["content"]
    eng.nav.agent.active = False
    assert "Navigation is active" not in eng._system()["content"]


@pytest.mark.parametrize("phrase", [
    "Okay, please approve with Face ID.",
    "Yes, go ahead and approve the payment using my face I D.",
    "So, use FaceID please.",
])
@arun
async def test_spoken_face_approval_stops_before_model(home, phrase):
    from cabin.engine import Engine

    eng, pay = make(home, PAY_SIM_FACE="accept")
    seed_known(pay)
    await pay.begin(cart(4.0))
    assert await Engine._intercept(eng, phrase)
    await wait_task(pay)
    assert pay.ledger.entries()[-1].payload["method"] == "face"


@arun
async def test_face_requests_without_clear_approval_never_start_verification(home):
    from cabin.engine import Engine

    eng, pay = make(home)
    assert await Engine._intercept(eng, "Please approve with Face ID")
    assert "no payment" in eng.spoken[-1]
    await pay.begin(cart())
    for phrase in ("Don't approve with Face ID", "How do I approve with Face ID?", "Face ID, not yet"):
        assert await Engine._intercept(eng, phrase)
        assert pay.co.task is None
        assert "didn't start" in eng.spoken[-1]
