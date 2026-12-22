"""Payment: checkout card, saved-card wallet, DriveAuth approval ladder and one-time codes.

``install(engine)`` sets ``engine.payment``. The commerce module hands over a cart with
``await engine.payment.begin(cart_snapshot)``; from there the checkout lives on one generic assistant card
(lines, total, active card, approve / swap / cancel actions) and a set of turn intercepts, so "approve",
"cancel", "pay with my Mastercard" and spoken one-time codes are handled without reaching the language model.

The approval decision belongs to DriveAuth (voice, then face, then a one-time code) through
``cabin.services.driveauth_bridge``. Only tokens, brand and last four digits exist in this process.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import difflib
import inspect
import logging
import re
import secrets
import time
from dataclasses import dataclass, field
from typing import Any

from .services.driveauth_bridge import VerifierBridge
from .services.face_preview import face_caption
from .wallet import SavedCard, Wallet, data_dir, normalise_brand

log = logging.getLogger("payment")
DRIVE_ASK_TTL_S = 30.0
RECENT_PAID_S = 4 * 3600.0          # paid orders the model is reminded of, matching the conversation resume window

OCCUPANT = "driver1"
PHONE = "+10000000000"
VERIFY_TIMEOUT_S = 180.0
CHARGE_SETTLE_S = 45.0              # longest a cancel waits for a charge already sent to the card network
MAX_ATTEMPTS = 3
OTP_LENGTH = 6

APPROVE_RE = re.compile(
    r"^(?:yes|yeah|yep|ok|okay|sure|approve|confirm|go ahead|pay|pay now|do it|approve it|approve payment|"
    r"confirm payment|yes please|please do|approve with voice(?: id)?|use voice(?: id)?|voice id)$")
FACE_RE = re.compile(
    r"^(?:(?:ok|okay|yes|yeah|sure|please|now|so|um|uh|hey|nova|go ahead(?: and)?|can you|could you) )*"
    r"(?:(?:approve|confirm|pay)(?: (?:the )?(?:payment|it))? (?:with|using) |use )?"
    r"(?:my )?face(?: ?i ?d)?(?: please)?$"
)
FACE_REQUEST_RE = re.compile(r"\b(?:face ?i ?d|(?:with|using|use) (?:my )?face)\b")
CANCEL_RE = re.compile(
    r"^(?:cancel|cancel (?:it|that|checkout|the order|the payment|payment|my order)|never ?mind|stop|forget it|"
    r"don'?t pay|abort|no|nope|no thanks)$")
SWAP_RE = re.compile(
    r"\b(?:pay with|use|switch to|charge|put it on)\b.*\b(master ?card|visa|other card|another card|"
    r"different card|my other card)\b|\b(?:change|swap|switch) (?:the |my )?card\b")
GREETING_RE = re.compile(r"^(?:hey |ok |okay )?(?:nova|aria)[, ]+")
DRIVE_YES_RE = re.compile(
    r"^(?:yes|yeah|yep|sure|ok|okay|drive there|drive|let'?s go|take me there|yes drive there)$")
DRIVE_NO_RE = re.compile(r"^(?:no|nope|not now|no thanks|don't|do not)$")
# A spoken answer to "Drive there?" rarely stops at one word ("yes, of course", "nah, later"), so the
# reply is read by how it starts; any refusal word anywhere makes it a no ("yes but not now").
_DRIVE_YES_START = re.compile(
    r"^(?:yes|yeah|yep|yup|sure|ok|okay|of course|please|go ahead|let'?s go|drive|take me|absolutely|definitely)\b")
_DRIVE_NO_START = re.compile(r"^(?:no|nope|nah|not now|not yet|later|don'?t|do not|never ?mind|cancel)\b")
_DRIVE_NO_WORD = re.compile(r"\b(?:no|not|don'?t|later|nah|cancel)\b")

# F455 results that mean nobody was in front of the camera, as opposed to a face that did not match.
NO_FACE_STATUSES = frozenset({"NoFaceDetected", "NoDriverFace", "Timeout", "NoResult"})

# Below these totals a card payment is refused by the processor, so the checkout never opens.
MIN_CARD_TOTAL = {"INR": 50.0, "USD": 0.50, "EUR": 0.50, "GBP": 0.30}

DIGIT_WORDS = {"zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
               "six": "6", "seven": "7", "eight": "8", "nine": "9"}
# How on-device ASR tends to mishear a digit spoken on its own. Used only while a code is awaited.
OTP_HOMOPHONES = {
    "o": "0", "nil": "0", "ought": "0", "won": "1", "wan": "1", "to": "2", "too": "2", "do": "2", "tu": "2",
    "tree": "3", "free": "3", "for": "4", "fore": "4", "full": "4", "fall": "4", "fire": "5", "fife": "5", "hive": "5", "sex": "6",
    "sick": "6", "sticks": "6", "sound": "7", "summer": "7", "sever": "7", "heaven": "7", "egg": "8",
    "ate": "8", "hate": "8", "night": "9", "nein": "9", "mine": "9"}
OTP_FILLER = {"it", "its", "it's", "is", "the", "code", "my", "otp", "pin", "number", "here", "this",
              "that", "um", "uh", "and", "a", "please", "nova", "hey", "ok", "okay", "yes"}


def normalise(text: str) -> str:
    t = re.sub(r"[^\w\s'\-]", " ", text.lower())
    t = re.sub(r"\s+", " ", t).strip()
    return GREETING_RE.sub("", t).strip()


TEENS = {"ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14", "fifteen": "15",
         "sixteen": "16", "seventeen": "17", "eighteen": "18", "nineteen": "19"}
TENS = {"twenty": "2", "thirty": "3", "forty": "4", "fourty": "4", "fifty": "5", "sixty": "6", "seventy": "7",
        "eighty": "8", "ninety": "9"}
REPEATS = {"double": 2, "triple": 3, "treble": 3}


def _digit_token(tok: str) -> str | None:
    if tok.isdigit():
        return tok
    if tok in DIGIT_WORDS:
        return DIGIT_WORDS[tok]
    if tok in OTP_HOMOPHONES:
        return OTP_HOMOPHONES[tok]
    close = difflib.get_close_matches(tok, DIGIT_WORDS, n=1, cutoff=0.75)
    return DIGIT_WORDS[close[0]] if close else None


def spoken_digits(text: str, lenient: bool = False) -> str | None:
    """The digit string when ``text`` is nothing but digits or digit words; otherwise None.

    ``lenient`` (a code is awaited) reads the longest unbroken run of digit words in the utterance, so
    "say it from the start, it is two four nine..." keeps the code and drops the stray "to". Inside a run
    it skips filler, reads "forty eight" as 4 8 and "double five" as 5 5, and repairs common mishearings."""
    toks = [t for t in re.split(r"[\s\-]+", normalise(text)) if t]
    if not lenient:
        out = ""
        for tok in toks:
            if tok.isdigit():
                out += tok
            elif tok in DIGIT_WORDS:
                out += DIGIT_WORDS[tok]
            else:
                return None
        return out or None
    runs, cur, i = [], "", 0
    while i < len(toks):
        tok = toks[i]
        i += 1
        got = None
        if tok.isdigit():
            got = tok
        elif tok in DIGIT_WORDS:
            got = DIGIT_WORDS[tok]
        elif tok in REPEATS and i < len(toks) and (d := _digit_token(toks[i])) is not None:
            got = d * REPEATS[tok]
            i += 1
        elif tok in TEENS:
            got = TEENS[tok]
        elif tok in TENS:
            nxt = toks[i] if i < len(toks) else ""
            unit = DIGIT_WORDS.get(nxt) if nxt not in ("o", "oh") else None
            got = TENS[tok] + (unit if unit and unit != "0" else "0")
            i += 1 if unit and unit != "0" else 0
        elif tok in OTP_FILLER:
            continue                                    # "it is", "and", "um" never break a run
        else:
            got = _digit_token(tok)
        if got is None:
            if cur:
                runs.append(cur)
            cur = ""
        else:
            cur += got
    if cur:
        runs.append(cur)
    best = ""
    for run in runs:                                    # longest wins; a tie goes to the later one
        if len(run) >= len(best):
            best = run
    return best or None


def is_yes(text: str) -> bool:
    """A confirmation, even with words around it ("yes, confirmed", "yes I think so, yes")."""
    words = set(normalise(text).split())
    return bool(words & YES_WORDS) and not words & NO_WORDS


def drive_reply(text: str) -> str | None:
    """The driver's answer to "Drive there?": ``"yes"``, ``"no"``, or None when they said something else."""
    t = normalise(text)
    if not t:
        return None
    if DRIVE_NO_RE.match(t) or _DRIVE_NO_START.match(t):
        return "no"
    if DRIVE_YES_RE.match(t) or _DRIVE_YES_START.match(t):
        return "no" if _DRIVE_NO_WORD.search(t) else "yes"
    return None


def is_redo(text: str) -> bool:
    words = set(normalise(text).split())
    return bool(words & NO_WORDS) and not words & YES_WORDS


def spaced(code: str) -> str:
    """4 8 2, 9 1 7: digits apart, in groups of three, so the voice reads them one by one."""
    return ", ".join(" ".join(code[i:i + 3]) for i in range(0, len(code), 3))


YES_WORDS = {"yes", "yeah", "yep", "yup", "ya", "yah", "correct", "confirm", "confirmed", "right", "sure",
             "exactly", "perfect", "proceed", "submit", "affirmative"}
NO_WORDS = {"no", "nope", "wrong", "incorrect", "again", "redo", "not", "nah"}


def money(amount: float, currency: str = "USD") -> str:
    symbol = {"USD": "$", "EUR": "€", "GBP": "£", "INR": "₹"}.get(currency.upper())
    return f"{symbol}{amount:,.2f}" if symbol else f"{amount:,.2f} {currency.upper()}"


SPOKEN_UNITS = {"USD": ("dollar", "dollars", "", ""), "INR": ("rupee", "rupees", "paisa", "paise"),
                "EUR": ("euro", "euros", "cent", "cents"), "GBP": ("pound", "pounds", "penny", "pence")}


def money_words(amount: float, currency: str = "USD") -> str:
    """An amount the voice reads naturally: "74 rupees 39 paise", "4 dollars 50"."""
    whole, cents = divmod(round(amount * 100), 100)
    cur = currency.upper()
    one, many, sub_one, sub_many = SPOKEN_UNITS.get(cur, (cur, cur, "", ""))
    text = f"{whole} {one if whole == 1 else many}"
    if cents:
        text += f" {cents}" + (f" {sub_one if cents == 1 else sub_many}" if sub_one else "")
    return text


def below_card_minimum(total: float, currency: str) -> float | None:
    """The card minimum for ``currency`` when ``total`` is under it, else None."""
    floor = MIN_CARD_TOTAL.get(currency.upper())
    return floor if floor is not None and round(total, 2) < floor else None


@dataclass
class Checkout:
    id: str
    cart: dict
    card_token: str
    stage: str = "review"            # review | verifying | otp | capturing | done | closed
    method: str = ""                 # voice | face
    detail: str = ""
    attempts: int = 0
    task: asyncio.Task | None = None
    verifier: Any = None
    otp: Any = None
    waiter: asyncio.Future | None = None
    phone_note: str = ""
    risk: dict = field(default_factory=dict)
    closed: bool = False
    heard: str = ""                  # digits of the spoken code so far
    confirming: bool = False         # six digits heard and read back; waiting for yes
    approving: bool = False          # an approval was accepted and its verification has not finished
    charge_attempt: int = 1          # idempotency attempt; moves on only after a definite decline
    charge_task: asyncio.Future | None = None
    cancel_requested: bool = False   # a cancel arrived while the charge was in flight
    cancel_announce: bool = True
    settled: asyncio.Event = field(default_factory=asyncio.Event)   # set once an in-flight charge is resolved

    @property
    def total(self) -> float:
        return float(self.cart.get("total") or 0.0)

    @property
    def currency(self) -> str:
        return str(self.cart.get("currency") or "USD")

    @property
    def place_name(self) -> str:
        return str((self.cart.get("place") or {}).get("name") or "your order")


class PaymentHost:
    """What the DriveOS verifier needs from the application (its ``Host`` protocol)."""

    def __init__(self, pay: Payment):
        self.pay = pay

    async def announce(self, text: str) -> None:
        await self.pay.say(text)

    def set_capturing(self, on: bool) -> None:
        return None

    def set_status(self, stage: str, challenge: str | None, detail: str) -> None:
        co = self.pay.co
        if co is not None and stage != "otp":
            co.detail = detail
            self.pay.render()

    def set_risk(self, risk: dict) -> None:
        if self.pay.co is not None:
            self.pay.co.risk = dict(risk)

    def payment_context(self) -> dict[str, Any]:
        co = self.pay.co
        assert co is not None
        place = co.cart.get("place") or {}
        ctx: dict[str, Any] = {"amount": co.total, "merchant": co.place_name,
                               "known": self.pay.known_merchant(str(place.get("id") or ""))}
        v = getattr(self.pay.engine, "vehicle", None)
        if v is not None:
            ctx["vehicle"] = {"lat": v.lat, "lon": v.lon, "speed_kmh": 0.0, "parked": True}
        if place.get("lat") is not None and place.get("lon") is not None:
            ctx["merchant_location"] = {"lat": float(place["lat"]), "lon": float(place["lon"])}
        return ctx

    async def otp_roundtrip(self, timeout_s: float) -> bool:
        hook = self.pay.on_otp
        if hook is not None:
            await hook("start")
        try:
            return await self.pay.otp_roundtrip(timeout_s)
        finally:
            if hook is not None:
                await hook("end")

    async def hold_face_result(self, states: tuple[str, ...] = ("verified", "failed")) -> None:
        """Keep the camera result on the card before a one-time code replaces it, as DriveOS does."""
        co = self.pay.co
        state = face_caption()["state"]
        if co is None or co.method != "face" or state not in states:
            return
        self.pay.render()
        await asyncio.sleep(1.2)


class Payment:
    def __init__(self, engine, wallet: Wallet | None = None, bridge: VerifierBridge | None = None):
        self.engine = engine
        cfg = engine.cfg
        home = data_dir() if wallet is None else wallet.dir
        self.wallet = wallet or Wallet(home)
        self.bridge = bridge or VerifierBridge(
            home, simulated=bool(getattr(engine, "explicit_sim", getattr(engine, "sim", False))),
            sim_voice=cfg.get("PAY_SIM_VOICE", "accept"), sim_face=cfg.get("PAY_SIM_FACE", "accept"),
            step_s=cfg.num("PAY_SIM_STEP_S", 0.9), stt=lambda: getattr(engine, "stt", None),
            cfg=cfg)
        self.host = PaymentHost(self)
        self.co: Checkout | None = None
        self._drive: dict | None = None
        self._drive_at = 0.0
        self._extra_line = ""
        self._started = time.time()
        self._lock: asyncio.Lock | None = None
        self._ledger = None
        self._otp = None
        self.phone = PHONE                       # where a one-time code goes
        self.sms_code = False                    # the code arrives by text message, not as a notice on the screen
        self.charger = None                      # card charge adapter (``create_and_capture``); None = no external charge
        self.on_begin = None                     # ``async fn(co)``: a checkout opened (the flows layer follows it)
        self.on_otp = None                       # ``async fn(phase)``, phase "start" or "end": DriveAuth asked for a code
        self.drive_offer = None                  # ``async fn(place) -> bool``: takes over the "Drive there?" ask

    def use_otp(self, service) -> None:
        """Issue and check one-time codes through ``service`` (``issue(phone, purpose)``, ``verify(id, code)``)."""
        self._otp = service

    def refresh_verifiers(self) -> None:
        """Rebuild the Voice ID / Face ID verifiers on the next checkout (call after an enrollment)."""
        self.bridge.reset()

    # setup -------------------------------------------------------------------
    @property
    def otp(self):
        if self._otp is None:
            from driveos.wallet.auth import OtpService, PhoneNotificationDelivery
            self._otp = OtpService(PhoneNotificationDelivery(self._phone_notify), length=OTP_LENGTH,
                                   max_attempts=MAX_ATTEMPTS)
        return self._otp

    def _phone_notify(self, code: str, purpose: str) -> None:
        if self.co is not None:
            self.co.phone_note = code
        self.engine.emit("notice", {"code": code, "purpose": purpose})

    @property
    def ledger(self):
        if self._ledger is None:
            from driveos.core.keys import FileKeyStore
            from driveos.wallet.ledger import Ledger
            self._ledger = Ledger(self.wallet.dir / "ledger.db", FileKeyStore(self.wallet.dir / "ledger.key"))
        return self._ledger

    def known_merchant(self, merchant_id: str) -> bool:
        try:
            return bool(merchant_id) and self.ledger.has_completed_with(OCCUPANT, merchant_id)
        except Exception:                                            # noqa: BLE001
            return False

    def install(self) -> None:
        eng = self.engine
        eng.payment = self
        eng.tools.extend(
            [{"type": "function", "function": {
                "name": "pay_list_cards",
                "description": "List the payment cards saved in the wallet (brand and last four digits only) "
                               "and which one is active for checkout.",
                "parameters": {"type": "object", "properties": {}}}}],
            {"pay_list_cards": self.t_pay_list_cards},
            {"pay_list_cards": "Checking your cards"})
        for key, fn in (("approve_voice", self._act_voice), ("approve_face", self._act_face),
                        ("swap_card", self._act_swap), ("cancel", self._act_cancel),
                        ("drive_there", self._act_drive)):
            eng.action_handlers[key] = fn
        eng.intercepts.append(self.intercept)

    # tool --------------------------------------------------------------------
    async def t_pay_list_cards(self) -> tuple[dict, dict | None, dict | None]:
        active = self._active_card()
        cards = self.wallet.cards()
        result = {"cards": [{"brand": c.brand, "last4": c.last4, "expiry": c.expiry, "default": c.default,
                             "active": c.token == active.token} for c in cards],
                  "checkout_open": self.co is not None}
        rows = [{"icon": "send", "label": c.brand, "value": f"••{c.last4} · exp {c.expiry}"
                 + (" · active" if c.token == active.token else ""),
                 "tint": "#8EF0C4" if c.token == active.token else ""} for c in cards]
        card = {"kind": "wallet", "title": "Your cards", "subtitle": f"{active.label} is the default for checkout",
                "rows": rows, "actions": []}
        return result, card, None

    def _active_card(self) -> SavedCard:
        if self.co is not None:
            c = self.wallet.get(self.co.card_token)
            if c is not None:
                return c
        return self.wallet.default()

    # checkout ----------------------------------------------------------------
    async def begin(self, cart_snapshot: dict) -> dict:
        lines = list(cart_snapshot.get("lines") or [])
        total = float(cart_snapshot.get("total") or 0)
        if not lines or total <= 0:
            return {"status": "empty_cart", "message": "There is nothing to pay for yet."}
        currency = str(cart_snapshot.get("currency") or "USD").upper()
        floor = below_card_minimum(total, currency)
        if floor is not None:
            return {"status": "below_minimum", "minimum": floor, "total": round(total, 2), "currency": currency,
                    "message": f"The minimum card payment is {money(floor, currency)}; this order is "
                               f"{money(total, currency)}.",
                    "instruction": "No checkout was opened and nothing was charged. Tell the driver the card "
                                   "minimum in one short sentence and ask whether to add something."}
        if self.co is not None:
            await self._close(self.co, announce=False)
        if self._lock is None:
            self._lock = asyncio.Lock()
        self.co = co = Checkout(id="co_" + secrets.token_hex(6), cart=dict(cart_snapshot),
                                card_token=self.wallet.default().token)
        self._set_system_line(co)
        self.render()
        if self.on_begin is not None:
            await self.on_begin(co)
        idle = getattr(self.engine, "state", "idle") == "idle"
        if idle:
            await self.say(f"Your total is {money_words(co.total, co.currency)} at {co.place_name}, "
                           f"paying with your {self._active_card().spoken}. Say approve, or use Face ID.")
        return {"status": "awaiting_approval", "total": round(co.total, 2), "currency": co.currency,
                "card": self._active_card().label,
                "instruction": "A checkout card is on screen. Tell the driver the total and card, and ask them "
                               "to say approve or use Face ID. Do not repeat the cart."}

    def _set_system_line(self, co: Checkout | None) -> None:
        if self._extra_line in self.engine.system_extra:
            self.engine.system_extra.remove(self._extra_line)
        self._extra_line = ""
        if co is not None:
            self._extra_line = (f"A checkout for {money(co.total, co.currency)} at {co.place_name} is open and "
                                "waiting for the driver's approval. Approval, cancellation, card changes and "
                                "one-time codes are handled outside the conversation; never ask for or repeat "
                                "card numbers or codes.")
            self.engine.system_extra.append(self._extra_line)

    def status_line(self, now: dt.datetime) -> str:
        """The live order state for the system message, rebuilt every turn.

        Payments happen outside the model's history and a resumed conversation can still mention a cart from
        before a restart, so this line is the one the model must trust: the open checkout, the orders paid in the
        last few hours (from the ledger on disk) and when the app started."""
        co = self.co
        parts = [f"a checkout for {money(co.total, co.currency)} at {co.place_name} is open and waiting for the "
                 "driver's approval" if co is not None and not co.closed else "no checkout is open"]
        paid = self._recent_paid(now)
        if paid:
            parts.append("paid and placed (nothing left to pay for these): " + "; ".join(paid))
        started = dt.datetime.fromtimestamp(self._started, now.tzinfo).strftime("%-I:%M %p")
        return ("Order status (live, and newer than anything earlier in this conversation or its summary): "
                + "; ".join(parts) + f". The app started at {started}; carts and checkouts mentioned before then no "
                "longer exist, so call shop_view_cart before talking about a cart.")

    def _recent_paid(self, now: dt.datetime) -> list[str]:
        try:
            rows = self.ledger.recent_transactions(10)
        except Exception:                                            # noqa: BLE001
            log.debug("ledger unavailable for the order status", exc_info=True)
            return []
        out: list[str] = []
        for t in rows:
            snap = t.get("snapshot") or {}
            lines = snap.get("lines") or []
            if t.get("state") != "captured" or not lines:
                continue
            try:
                when = dt.datetime.fromisoformat(str(t["created_at"]))
            except (KeyError, ValueError):
                continue
            if when.tzinfo is None:
                when = when.replace(tzinfo=dt.timezone.utc)
            if (now - when).total_seconds() > RECENT_PAID_S:
                continue
            items = ", ".join(f"{ln.get('qty', 1)}x {ln.get('name', 'item')}" for ln in lines[:6])
            total = money(int(t.get("total_minor") or 0) / 100, str(t.get("currency") or "USD"))
            out.append(f"{when.astimezone(now.tzinfo).strftime('%-I:%M %p')} at {snap.get('place') or 'a shop'}: "
                       f"{items}, {total}")
            if len(out) == 3:
                break
        return out

    # rendering ---------------------------------------------------------------
    def snapshot(self) -> dict:
        co = self.co
        if co is None:
            return {"stage": "closed"}
        card = self._active_card()
        return {"id": co.id, "stage": co.stage, "method": co.method, "detail": co.detail,
                "card": {"brand": card.brand, "last4": card.last4, "expiry": card.expiry},
                "total": round(co.total, 2), "currency": co.currency, "place": co.place_name,
                "otp_pending": co.stage == "otp" and co.waiter is not None,
                "otp_attempts_left": getattr(co.otp, "attempts_left", MAX_ATTEMPTS) if co.otp else MAX_ATTEMPTS,
                "attempts": co.attempts, "simulated": bool(self.bridge.simulated)}

    def build_card(self) -> dict:
        co = self.co
        assert co is not None
        card = self._active_card()
        rows = []
        for ln in co.cart.get("lines", []):
            qty = int(ln.get("qty") or 1)
            rows.append({"icon": "sparkle", "label": f"{qty} × {ln.get('name', 'Item')}",
                         "value": money(float(ln.get("unit_price") or 0) * qty, co.currency)})
        rows.append({"icon": "flag", "label": "Total", "value": money(co.total, co.currency), "tint": "#FFD27A"})
        rows.append({"icon": "user", "label": "Pay with", "value": f"{card.label} · exp {card.expiry}"})
        sub = f"{co.place_name} · {money(co.total, co.currency)} · {card.label}"
        if co.stage == "verifying":
            rows.append({"icon": "mic" if co.method == "voice" else "user",
                         "label": "Voice ID" if co.method == "voice" else "Face ID",
                         "value": co.detail or "Checking", "tint": "#9FA8FF"})
        elif co.stage == "otp":
            left = getattr(co.otp, "attempts_left", MAX_ATTEMPTS)
            rows.append({"icon": "phone", "label": "One-time code",
                         "value": f"Say or type the {OTP_LENGTH}-digit code · {left} tries left", "tint": "#9FA8FF"})
            rows.append({"icon": "bell", "label": "Phone notification",
                         "value": "Tap the bell at the top right"})
        elif co.detail:
            rows.append({"icon": "bell", "label": "Status", "value": co.detail, "tint": "#FFB25E"})
        real = self.bridge.real_methods()
        if self.bridge.simulated:
            rows.append({"icon": "pulse", "label": "Verification", "value": "Simulated check — not a real Face ID"})
        elif real:
            rows.append({"icon": "pulse", "label": "Verification", "value": " and ".join(real) + " (on this device)"})
        busy = co.stage in ("verifying", "otp", "capturing")
        actions = [] if busy else [
            {"key": "approve_voice", "text": "Approve with Voice ID", "icon": "mic", "primary": True},
            {"key": "approve_face", "text": "Approve with Face ID", "icon": "user"},
            {"key": "swap_card", "text": "Use other card", "icon": "send"}]
        actions.append({"key": "cancel", "text": "Cancel", "icon": "close"})
        card = {"kind": "checkout", "title": f"Checkout · {co.place_name}", "subtitle": sub, "rows": rows,
                "actions": actions}
        if co.method == "face" and co.stage == "verifying":
            cap = face_caption()
            card["hero"] = {"kind": "face", "source": "image://facepreview/frame",
                            "label": cap["line"], "state": cap["state"]}
        return card

    def render(self) -> None:
        if self.co is None:
            return
        card = self.build_card()
        self.engine.last_card = card
        self.engine.emit("card", card)
        self.engine.emit("checkout", self.snapshot())

    async def say(self, text: str) -> None:
        eng = self.engine
        eng.emit("reply", text)
        if self._lock is None:
            self._lock = asyncio.Lock()
        async with self._lock:
            try:
                q: asyncio.Queue = asyncio.Queue()
                q.put_nowait(text)
                q.put_nowait(None)
                await eng._speak_loop(q)
            except Exception:
                log.exception("could not speak")
            finally:
                if getattr(eng, "state", "") == "speaking":
                    eng._set_state("idle", "")

    # approval ----------------------------------------------------------------
    def start_approval(self, method: str) -> bool:
        co = self.co
        if co is None or co.closed or co.stage in ("done", "closed"):
            return False
        if (co.task is not None and not co.task.done()) or co.stage in ("verifying", "otp", "capturing"):
            asyncio.ensure_future(self.say("I'm already checking. One moment."))
            return True
        co.task = asyncio.ensure_future(self._verify(co, method))
        return True

    def _watch_face(self, method: str):
        """Redraw the checkout card when the camera hub changes, on the Qt thread's event loop."""
        if method != "face":
            return lambda: None
        try:
            from driveos.biometrics.preview import HUB
        except Exception:  # noqa: BLE001
            return lambda: None
        loop = asyncio.get_running_loop()
        seen: dict[str, str | None] = {"state": None}

        def refresh() -> None:
            co = self.co
            if co is None or co.method != "face" or co.stage != "verifying":
                return
            state = face_caption()["state"]
            if state == seen["state"]:
                return
            seen["state"] = state
            self.render()

        def on_state() -> None:
            loop.call_soon_threadsafe(refresh)

        HUB.add_state_listener(on_state)

        def stop() -> None:
            HUB.remove_state_listener(on_state)

        return stop

    async def _verify(self, co: Checkout, method: str) -> None:
        result, detail, count = await self._run_verifier(co, method)
        if result is None and not count:
            await self._declined(co, detail, count=False)
            return
        if co.closed:
            return
        if result is not None and result.success:
            await self._capture(co, result)
        else:
            await self._declined(co, self._face_miss(co, method)
                                 or (result.detail if result is not None else detail) or "Not verified")

    @staticmethod
    def _face_miss(co: Checkout, method: str) -> str:
        """"I couldn't see your face" when the camera saw nobody; DriveAuth reports every face miss as a mismatch."""
        if method != "face":
            return ""
        seen = getattr(getattr(getattr(co.verifier, "seam", None), "face", None), "last", None)
        if str(getattr(seen, "status", "")) in NO_FACE_STATUSES:
            return "I couldn't see your face. Look at the camera and try again"
        return ""

    async def _run_verifier(self, co: Checkout, method: str):
        """Run the DriveAuth verifier for ``method``: ``(result, detail, counts_as_attempt)``.

        ``result`` is None when that method does not exist on this device (``counts_as_attempt`` False) or the
        verifier raised. DriveAuth decides inside ``verify`` whether a one-time code is needed."""
        co.method, co.stage, co.detail = method, "verifying", ""
        self.render()
        stop_face = self._watch_face(method)
        try:
            verifier = self.bridge.verifier_for(method, self.host)
            if verifier is None and self.bridge.unavailable:
                return None, ("I can't verify you right now — the face camera isn't available, "
                              "so I won't take the payment."), False
            if verifier is None:
                other = "Face ID" if method == "voice" else "Voice ID"
                return None, (f"{'Voice' if method == 'voice' else 'Face'} ID isn't available on this "
                              f"device. Try {other}."), False
            co.verifier = verifier
            try:
                return await verifier.verify(VERIFY_TIMEOUT_S), "", True
            except asyncio.CancelledError:
                raise
            except Exception as e:
                log.exception("verification failed")
                return None, f"Verification error: {type(e).__name__}", True
        finally:
            stop_face()

    async def _declined(self, co: Checkout, detail: str, *, count: bool = True) -> None:
        if co.closed:
            return
        if count:
            co.attempts += 1
        co.stage, co.detail, co.otp, co.phone_note = "review", detail, None, ""
        if co.attempts >= MAX_ATTEMPTS:
            await self._close(co, announce=False)
            await self.say("Too many failed attempts, so I cancelled the checkout.")
            return
        self.render()
        await self.say(f"{detail.rstrip('.')}. You can try again, switch method, or cancel.")

    async def _capture(self, co: Checkout, result) -> bool:
        """Capture the payment after a successful verification; False when the charge was declined.

        Entered once per checkout: the stage moves to ``capturing`` before the first await, so a second approval
        that reaches this point is refused."""
        if co.closed or co.stage in ("capturing", "done"):
            return False
        co.stage = "capturing"
        try:
            return await self._capture_once(co, result)
        finally:
            co.settled.set()

    async def _capture_once(self, co: Checkout, result) -> bool:
        card = self._active_card()
        place = co.cart.get("place") or {}
        minor = round(co.total * 100)
        tier = str(getattr(result.tier, "value", result.tier))
        charge_id = ""
        if self.charger is not None:
            charged = await self._charge(co, card, minor, tier)
            if charged is None:
                return False
            charge_id = charged
        snapshot = {"lines": [{"name": ln.get("name"), "qty": ln.get("qty"), "unit_price": ln.get("unit_price")}
                              for ln in co.cart.get("lines", [])],
                    "card": {"brand": card.brand, "last4": card.last4}, "place": place.get("name")}
        info = {"method": co.method, "auth": result.method, "tier": tier, "rule": co.risk.get("rule", ""),
                "total_minor": minor, "currency": co.currency, "card": f"{card.brand} ..{card.last4}"}
        if charge_id:
            info["charge"] = charge_id
        try:
            self.ledger.upsert_transaction(co.id, state="captured", occupant_id=OCCUPANT, payer_id=OCCUPANT,
                                           merchant_id=str(place.get("id") or "unknown"), provider="nova-cabin",
                                           total_minor=minor, currency=co.currency, tier=tier, snapshot=snapshot)
            self.ledger.append(co.id, "authorised", info)
            self.ledger.append(co.id, "captured", info)
        except Exception:
            log.exception("ledger write failed")
        co.stage = "done"
        verified = "Voice ID"
        hero = None
        if co.method == "face":
            cap = face_caption()
            verified = cap["line"] if cap["state"] == "verified" else "Face verified"
        target = self._drive_target(place)                 # the camera is done; the trip is what matters now
        receipt = {"kind": "receipt", "title": f"Paid · {co.place_name}",
                   "subtitle": f"{money(co.total, co.currency)} · {card.label}",
                   "hero": hero,
                   "rows": [{"icon": "flag", "label": "Total", "value": money(co.total, co.currency),
                             "tint": "#8EF0C4"},
                            {"icon": "user", "label": "Verified", "value": verified},
                            {"icon": "clock", "label": "Receipt", "value": co.id}],
                   "actions": ([{"key": "drive_there", "text": "Navigate there", "icon": "route", "primary": True}]
                               if target else [])}
        self.engine.last_card = receipt
        self.engine.emit("card", receipt)
        self.engine.emit("checkout", {**self.snapshot(), "stage": "done"})
        self._release_cart()
        self.co = None
        co.closed = True
        co.settled.set()
        self._set_system_line(None)
        self._drive = target
        self._drive_at = time.monotonic()
        if target:
            self._map_task = asyncio.ensure_future(self._receipt_map(receipt, target))
        offered = self.drive_offer is not None and bool(target)
        if self._drive and not offered:
            self.engine.emit("ask", {"text": "Drive there?", "kind": "drive_there", "place": self._drive.get("name")})
        if co.cancel_requested:
            await self.say(f"The payment went through before the cancel: {money_words(co.total, co.currency)} "
                           f"at {co.place_name}. Your receipt is on screen.")
        else:
            await self.say(f"Paid {money_words(co.total, co.currency)} with your {card.spoken}. "
                           "Your order is placed.")
        if offered and await self.drive_offer(dict(target)):
            self._drive = None
        return True

    async def _charge(self, co: Checkout, card: SavedCard, minor: int, tier: str) -> str | None:
        """The charge through ``self.charger``: its id, or None after the checkout went back to review."""
        place = co.cart.get("place") or {}
        meta = {"checkout_id": co.id, "merchant_id": str(place.get("id") or "unknown"), "tier": tier}
        meta["attempt"] = co.charge_attempt
        task = asyncio.ensure_future(self.charger.create_and_capture(
            minor, co.currency, {"brand": card.brand, "last4": card.last4}, meta))
        task.add_done_callback(lambda t: t.cancelled() or t.exception())       # never "exception was never retrieved"
        co.charge_task = task
        try:
            res = await asyncio.shield(task)
        except asyncio.CancelledError:
            raise
        except Exception as e:                                       # noqa: BLE001
            log.warning("charge failed: %s", type(e).__name__)
            if await self._cancelled_before_charge(co):               # the outcome is unknown: the key is reused
                return None
            await self._declined(co, "The payment could not be completed", count=False)
            return None
        if not getattr(res, "ok", False):
            unknown = bool(getattr(res, "unknown", False))
            if not unknown:
                co.charge_attempt += 1                                # a definite decline: the next try is new
            if await self._cancelled_before_charge(co, certain=not unknown):
                return None
            await self._declined(co, str(getattr(res, "detail", "") or "The card was declined"))
            return None
        return str(getattr(res, "id", "") or "")

    async def _cancelled_before_charge(self, co: Checkout, certain: bool = False) -> bool:
        """A cancel arrived during the charge and the charge did not go through: finish the cancel and say what
        is true. ``certain`` is False when the card network never answered."""
        if not co.cancel_requested:
            return False
        announce, co.cancel_requested = co.cancel_announce, False
        co.stage = "review"
        await self._close(co, announce=False)
        if announce:
            await self.say("Cancelled. Nothing was charged." if certain else
                           "Cancelled, but I could not confirm the card result. Check your card before paying again.")
        return True

    async def _receipt_map(self, receipt: dict, target: dict) -> None:
        """Add the car-to-shop route map under the receipt's button once it is drawn; the receipt never waits."""
        tools = getattr(self.engine, "tools", None)
        maps, v = getattr(tools, "maps", None), getattr(self.engine, "vehicle", None)
        if maps is None or v is None:
            return
        dest = (float(target["lat"]), float(target["lon"]))
        pins = [(v.lat, v.lon, "car"), (dest[0], dest[1], "dest")]
        try:
            try:
                coords = (await maps.route((v.lat, v.lon), dest)).coords
            except Exception:                                        # noqa: BLE001
                coords = None                                        # no route: still show both places
            img = await maps.render(w=1060, h=300, pins=pins, route=coords)
        except Exception as e:                                       # noqa: BLE001
            log.warning("receipt map failed: %s", type(e).__name__)
            return
        if self.engine.last_card is not receipt:
            return                                                   # the driver has moved on
        receipt["below"] = {"kind": "map", "source": img, "label": str(target.get("name") or "")}
        self.engine.emit("card", receipt)

    def _release_cart(self) -> None:
        shop = getattr(self.engine, "shop", None)
        for name in ("checkout_done", "clear_cart", "clear"):
            fn = getattr(shop, name, None)
            if callable(fn):
                try:
                    fn()
                    refresh = getattr(getattr(self.engine, "commerce", None), "refresh_summary", None)
                    if callable(refresh):
                        refresh()
                except Exception:
                    log.exception("cart release failed")
                return

    async def _close(self, co: Checkout, *, announce: bool = True) -> None:
        if co.stage == "capturing" and not co.closed:
            # The charge is already with the card network and cannot be recalled: wait for its answer, which
            # the capture reports truthfully (paid before the cancel, or nothing charged).
            if not co.cancel_requested:
                co.cancel_requested, co.cancel_announce = True, announce
            try:
                await asyncio.wait_for(co.settled.wait(), CHARGE_SETTLE_S)
                return
            except TimeoutError:
                if co.closed or co.stage != "capturing":
                    return
                log.warning("cancel: charge still unresolved after %ss", CHARGE_SETTLE_S)
                co.cancel_requested = False
                await self._teardown(co)
                if announce:
                    await self.say("I couldn't confirm whether the payment went through. "
                                   "Check your card before paying again.")
                return
        await self._teardown(co)
        if announce:
            await self.say("Okay, I cancelled the checkout. Nothing was charged.")

    async def _teardown(self, co: Checkout) -> None:
        co.closed = True
        if co.waiter is not None and not co.waiter.done():
            co.waiter.set_result(False)
        if co.verifier is not None and co.stage in ("verifying", "otp"):
            try:
                co.verifier.cancel()
            except Exception:
                log.exception("verifier cancel failed")
        if (co.task is not None and not co.task.done() and co.task is not asyncio.current_task()
                and co.stage != "capturing"):
            co.task.cancel()
        if self.co is co:
            self.co = None
        self._set_system_line(None)
        cancelled = {"kind": "checkout", "title": "Checkout cancelled", "subtitle": co.place_name,
                     "rows": [], "actions": []}
        self.engine.last_card = cancelled
        self.engine.emit("card", cancelled)
        self.engine.emit("checkout", {"stage": "closed"})

    # one-time code -------------------------------------------------------------
    async def otp_roundtrip(self, timeout_s: float) -> bool:
        co = self.co
        if co is None:
            return False
        purpose = f"{money_words(co.total, co.currency)} at {co.place_name}"
        co.otp = await self.otp.issue(self.phone, purpose)
        waiter: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
        co.waiter, co.stage, co.detail = waiter, "otp", ""
        self.render()
        where = ("I texted it" if self.sms_code else "I sent it")
        how = ("Say the code one digit at a time, or type it." if self.sms_code else
               "Open the bell at the top right, then say the code one digit at a time, or type it.")
        await self.say(f"For this one I need a code. {where} to your phone ending {self.phone[-4:]}. {how}")
        try:
            return bool(await asyncio.wait_for(waiter, timeout_s))
        except TimeoutError:
            return False
        finally:
            co.waiter = None
            co.phone_note = ""
            self.engine.emit("notice", {})
            if not co.closed:
                co.stage = "verifying"

    async def submit_code(self, digits: str, confirmed: bool = False) -> None:
        """Collect a spoken code across pauses, read it back, and check it only once the driver agrees."""
        co = self.co
        if co is None or co.otp is None or co.waiter is None or co.waiter.done():
            await self.say("I'm not waiting for a code right now.")
            return
        if not confirmed:
            if len(digits) == OTP_LENGTH or co.confirming:
                combined = digits                        # a whole code replaces whatever was heard
            else:
                combined = co.heard + digits
            co.confirming = False
            if len(combined) > OTP_LENGTH:
                co.heard = ""
                await self.say(f"That's {len(combined)} digits and I need {OTP_LENGTH}. "
                               "Please say the code again from the start.")
                return
            co.heard = combined
            if len(combined) < OTP_LENGTH:
                await self.say(f"I have {spaced(combined)}. Say the rest.")
                return
            co.confirming = True
            await self.say(f"I heard {spaced(combined)}. Say yes to confirm, or say the code again.")
            return
        code, co.heard, co.confirming = co.heard, "", False
        res = self.otp.verify(co.otp.challenge_id, code)
        if inspect.isawaitable(res):
            res = await res
        if res.success:
            co.waiter.set_result(True)
            return
        if res.detail in ("locked", "expired", "unknown-challenge"):
            co.waiter.set_result(False)
            return
        self.render()
        await self.say(f"That code didn't match. You have {co.otp.attempts_left} tries left.")

    # card actions --------------------------------------------------------------
    async def _act_voice(self, payload: dict) -> None:
        self.start_approval("voice")

    async def _act_face(self, payload: dict) -> None:
        self.start_approval("face")

    async def _act_drive(self, payload: dict) -> None:
        await self._drive_there()

    async def _act_swap(self, payload: dict) -> None:
        await self.swap_card(None)

    async def _act_cancel(self, payload: dict) -> None:
        if self.co is not None:
            await self._close(self.co)

    async def swap_card(self, brand: str | None) -> None:
        co = self.co
        if co is None:
            return
        if co.stage in ("verifying", "otp", "capturing"):
            await self.say("I can't change the card while I'm verifying. Cancel first.")
            return
        current = self.wallet.get(co.card_token)
        generic = brand is None or any(w in brand for w in ("other", "another", "different"))
        if not generic:
            target = self.wallet.by_brand(str(brand))
            if target is None:
                await self.say(f"I don't have a {normalise_brand(brand)} saved.")
                return
        else:
            target = self.wallet.other(co.card_token)
            if target is None or (current and target.token == current.token):
                await self.say("That's the only card in your wallet.")
                return
        co.card_token = target.token
        co.detail = ""
        self.render()
        await self.say(f"Switched to your {target.spoken}. Say approve when you're ready.")

    # intercept -------------------------------------------------------------------
    def _drive_target(self, place: dict) -> dict | None:
        target = dict(place or {})
        shop = getattr(self.engine, "shop", None)
        for src in (getattr(shop, "cart_place", None), getattr(shop, "place", None)):
            if src is None:
                continue
            for key in ("id", "name", "lat", "lon", "address"):
                if target.get(key) in (None, "") and getattr(src, key, None) not in (None, ""):
                    target[key] = getattr(src, key)
        if target.get("lat") is None or target.get("lon") is None:
            return None
        return target

    async def _drive_there(self) -> None:
        place = self._drive
        self._drive = None
        if not place:
            return
        nav = getattr(self.engine, "nav", None)
        agent = getattr(nav, "agent", None) if nav is not None else None
        if agent is None:
            await self.say("I can't start navigation right now.")
            return
        dest = type("Dest", (), {})()
        dest.id = str(place.get("id") or "")
        dest.name = str(place.get("name") or "destination")
        dest.lat = float(place["lat"])
        dest.lon = float(place["lon"])
        dest.address = str(place.get("address") or "")
        dest.category = ""
        try:
            await agent.start(dest)
        except Exception as exc:                                     # noqa: BLE001
            log.warning("drive there: %s", type(exc).__name__)
            await self.say("I couldn't start navigation.")

    async def intercept(self, text: str) -> bool:
        t = normalise(text)
        if self._drive and time.monotonic() - self._drive_at > DRIVE_ASK_TTL_S:
            self._drive = None
        face = FACE_RE.fullmatch(t)
        if self.co is None and face:
            await self.say("There is no payment awaiting approval.")
            return True
        if self.co is None and self._drive:
            reply = drive_reply(t)
            if reply == "yes":
                await self._drive_there()
                return True
            self._drive = None
            return reply == "no"
        co = self.co
        if co is None:
            return False
        if not t:
            return False
        waiting = co.stage == "otp" and co.waiter is not None and not co.waiter.done()
        if waiting and co.confirming:
            again = spoken_digits(t, lenient=True)
            if is_yes(t) or again == co.heard:                    # yes, or the same code said again
                await self.submit_code(co.heard, confirmed=True)
                return True
            if is_redo(t) and not (again and len(again) >= 3):
                co.heard, co.confirming = "", False
                await self.say("Okay. Say the code again.")
                return True
        digits = spoken_digits(t, lenient=waiting)
        if digits is not None and (4 <= len(digits) <= 6 or co.stage == "otp"):
            await self.submit_code(digits)
            return True
        if waiting and not CANCEL_RE.match(t):
            await self.say(f"I'm waiting for the {OTP_LENGTH}-digit code. Say it one digit at a time, "
                           "or type it.")
            return True
        if CANCEL_RE.match(t):
            await self._close(co)
            return True
        if face:
            if not self.start_approval("face"):
                await self.say("There is no payment awaiting approval.")
            return True
        if FACE_REQUEST_RE.search(t):
            await self.say("I didn't start a new check. To approve, say approve with Face ID.")
            return True
        if co.stage in ("verifying", "otp", "capturing"):
            if APPROVE_RE.match(t):
                await self.say("I'm already checking. One moment.")
                return True
            return False
        if APPROVE_RE.match(t):
            self.start_approval("voice")
            return True
        m = SWAP_RE.search(t)
        if m:
            await self.swap_card(m.group(1) if m.group(1) else None)
            return True
        return False


def install(engine) -> None:
    Payment(engine).install()
