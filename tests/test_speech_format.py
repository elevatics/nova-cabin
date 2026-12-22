"""Spoken forms of reply text: one row per rule family."""
import pytest

from cabin.pipeline.speech_format import format_speech

CASES = [
    # rupee and other currency amounts
    ("Pay ₹1,250 now", "Pay 1,250 rupees now"),
    ("That costs ₹ 480.", "That costs 480 rupees."),
    ("Just ₹1 left", "Just 1 rupee left"),
    ("Total ₹1,250.50", "Total 1,250 rupees 50 paise"),
    ("Total Rs. 300", "Total 300 rupees"),
    ("INR 2,000 charged", "2,000 rupees charged"),
    ("About ₹2.5 lakh", "About 2.5 lakh rupees"),
    ("It is $20", "It is 20 dollars"),
    # one-time codes and long digit strings, digit by digit
    ("Your OTP is 482913.", "Your OTP is 4 8 2 9 1 3."),
    ("Verification code: 4829", "Verification code: 4 8 2 9"),
    ("Say the PIN 1234 to confirm", "Say the PIN 1 2 3 4 to confirm"),
    ("Call 9876543210", "Call 9 8 7 6 5 4 3 2 1 0"),
    ("Order 482913 is ready", "Order 482913 is ready"),             # not a code
    ("Pay ₹12500000", "Pay 12500000 rupees"),                        # an amount, not a digit string
    # dates
    ("Due 2026-11-18", "Due 18 November 2026"),
    ("On 05/03/2027", "On 5 March 2027"),
    ("Not a date 31/13/2027", "Not a date 31/13/2027"),
    # times
    ("At 10:30 AM", "At 10 30 a m"),
    ("At 7:05 pm.", "At 7 oh 5 p m."),
    ("At 9:00 am", "At 9 a m"),
    ("Departs 14:05", "Departs 14 oh 5"),
    ("Departs 18:00", "Departs 18 o'clock"),
    # units
    ("5 km ahead", "5 kilometers ahead"),
    ("1 km ahead", "1 kilometer ahead"),
    ("Limit 60 km/h", "Limit 60 kilometers per hour"),
    ("It is 32°C", "It is 32 degrees Celsius"),
    ("Battery 45%", "Battery 45 percent"),
    ("Uses 18.5 kWh", "Uses 18.5 kilowatt hours"),
    ("About 12 min", "About 12 minutes"),
    ("Take the A5km road", "Take the A5km road"),
    # markdown and links
    ("**Bold** and `code`", "Bold and code"),
    ("See [the map](https://x.y/z) now", "See the map now"),
    ("Visit https://example.com today", "Visit today"),
    ("  spaced   out  ", "spaced out"),
]


@pytest.mark.parametrize("raw,spoken", CASES)
def test_format_speech(raw, spoken):
    assert format_speech(raw) == spoken


def test_clean_text_unchanged():
    assert format_speech("Turn left at the next light.") == "Turn left at the next light."


def test_interruption_note_stays_out_of_voice_display_and_model():
    from cabin.engine import clean_for_speech
    from cabin.prompt_prefix import prepare_trt_request
    marker = "(interrupted by the driver)"
    reply = "How can I help?"
    for i in range(1, len(marker)+1):
        assert clean_for_speech(reply + " …" + marker[:i]) == reply
    original = {"role": "assistant", "content": reply + " …" + marker}
    assert prepare_trt_request({"messages": [original]})["messages"][0]["content"] == reply
    assert original["content"].endswith(marker)
    assert clean_for_speech("Try (eco mode).") == "Try (eco mode)."
