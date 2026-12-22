from __future__ import annotations

import asyncio

from langchain_core.messages import AIMessage, ToolMessage

from cabin.agents.lc.grounding import (
    good_claim,
    ground,
    norm_url,
    rescue_findings,
    supported,
    vet,
)
from cabin.agents.lc.schemas import Claim, Findings, Source
from tests.lc_fakes import ScriptedChatModel


def _f(*claims, covered=True):
    return Findings(subtopic="T", claims=list(claims), covered=covered)


def _c(text, *urls, status="single_source"):
    return Claim(text=text, status=status, sources=[Source(url=u) for u in urls])


def test_ground_drops_unseen_urls():
    out = ground(_f(_c("kept", "https://a.com/x", "https://invented.com/z"), _c("gone", "https://invented.com/q")),
                 {"https://a.com/x"})
    assert [c.text for c in out.claims] == ["kept"]
    assert [s.url for s in out.claims[0].sources] == ["https://a.com/x"]
    assert out.covered is True


def test_ground_marks_uncovered_when_empty():
    out = ground(_f(_c("gone", "https://invented.com/q")), {"https://a.com/x"})
    assert out.claims == [] and out.covered is False
    assert ground(_f(covered=True), set()).covered is False


def test_ground_enforces_status():
    out = ground(_f(_c("same site", "https://a.com/x", "https://www.a.com/y", status="confirmed")),
                 {"https://a.com/x", "https://www.a.com/y"})
    assert out.claims[0].status == "single_source"


def test_url_normalisation():
    assert norm_url("HTTPS://Example.COM/Path/#frag") == "https://example.com/Path"
    assert norm_url("https://example.com/a/") == norm_url("https://EXAMPLE.com/a#x")
    out = ground(_f(_c("ok", "https://Example.com/a/#top")), {"https://example.com/a"})
    assert out.covered is True


def test_rescue_turns_tool_output_into_findings():
    model = ScriptedChatModel([AIMessage(content="", tool_calls=[{
        "name": "Findings", "id": "f1",
        "args": {"subtopic": "x", "claims": [{"text": "fact", "sources": [{"url": "https://a.com/x"}]}]}}])])
    msgs = [ToolMessage(content="<page url='https://a.com/x'>fact</page>", tool_call_id="t1", name="search")]
    out = asyncio.run(rescue_findings(model, "Sub", msgs))
    assert out is not None and out.subtopic == "Sub" and out.claims[0].text == "fact"
    sent = " ".join(str(m.content) for m in model.calls[0])
    assert "https://a.com/x" in sent and "Sub" in sent


def test_rescue_none_without_tool_output_or_on_failure():
    model = ScriptedChatModel([])
    assert asyncio.run(rescue_findings(model, "Sub", [])) is None
    msgs = [ToolMessage(content="x", tool_call_id="t1", name="search")]
    assert asyncio.run(rescue_findings(model, "Sub", msgs)) is None  # exhausted script raises -> None


# claim support and quality

_PAGE = "https://a.com/p"
_TEXT = {norm_url(_PAGE): "The SMAM scheme gives a 40 percent subsidy on tractors for small farmers in Tamil Nadu."}


def test_claim_with_number_absent_from_source_dropped():
    c = _c("The SMAM scheme gives a 50% subsidy on tractors for small farmers.", _PAGE)
    assert supported(c, _TEXT) is None
    assert supported(_c("The SMAM scheme gives a 40% subsidy on tractors for small farmers.", _PAGE), _TEXT)


def test_claim_names_mostly_present_passes():
    c = _c("Small farmers in Tamil Nadu get a SMAM subsidy through Kerala banks.", _PAGE)
    assert supported(c, _TEXT) is not None


def test_invented_scheme_name_dropped():
    c = _c("The KUSAN scheme (Kisan Udyog Anchal) provides tractor subsidies in Tamil Nadu for small farmers.", _PAGE)
    assert supported(c, _TEXT) is None


def test_unsupported_source_removed_supported_kept():
    other = "https://b.org/q"
    texts = {**_TEXT, norm_url(other): "Nothing relevant here at all."}
    out = supported(_c("The SMAM scheme gives a 40% subsidy on tractors.", other, _PAGE), texts)
    assert [s.url for s in out.sources] == [_PAGE]


def test_claim_without_numbers_or_names_passes_and_vet_counts():
    assert supported(_c("farmers can apply at the local office", _PAGE), {}) is not None
    stats = {}
    f = vet(_f(_c("The SMAM scheme gives a 50% subsidy on tractors for small farmers.", _PAGE),
               _c("The SMAM scheme gives a 40% subsidy on tractors for small farmers.", _PAGE),
               _c("PM Kisan Tractor Subsidy: Eligibility & How It Works", _PAGE)), _TEXT, stats)
    assert len(f.claims) == 1 and f.covered
    assert stats == {"dropped_low_quality": 1, "dropped_unsupported": 1}


def test_title_like_claims_dropped():
    assert not good_claim("PM Kisan Tractor Subsidy: Eligibility & How It Works")
    assert not good_claim("PM Kisan Tractor Yojana: Tractor Subsidy Scheme, Benefits, Eligibility & Online Apply Guide | BigHaat")
    assert good_claim("The scheme gives a 40% subsidy on tractors for small farmers.")


def test_short_or_verbless_claims_dropped():
    assert not good_claim("Subsidy is 40%")
    assert not good_claim("Details of the tractor subsidy for small farmers in the state:")
    assert not good_claim("tractor subsidy scheme for small farmers in the state")
    assert good_claim("the subsidy was announced for small farmers in the state")


def test_base_form_verbs_pass_quality():
    assert good_claim("Mini tractors typically cost 3 to 7 lakh rupees.")


def test_lakh_and_grouped_numbers_match_both_ways():
    page = {norm_url(_PAGE): "The tractor costs Rs 1,20,000 in the showroom for farmers."}
    assert supported(_c("The tractor costs Rs 1.2 lakh for farmers.", _PAGE), page) is not None
    page = {norm_url(_PAGE): "The tractor costs Rs 1.2 lakh in the showroom for farmers."}
    assert supported(_c("The tractor costs Rs 1,20,000 for farmers.", _PAGE), page) is not None
    from cabin.agents.lc.grounding import numbers_in
    assert numbers_in("2 crore and 3.5 million and 5k") == {"20000000", "3500000", "5000"}


def test_small_number_words_need_a_unit():
    from cabin.agents.lc.grounding import numbers_in
    assert numbers_in("one of the schemes") == set()
    assert numbers_in("a five year warranty and two acres") == {"5", "2"}
    assert numbers_in("twenty farmers") == {"20"}


def test_first_word_names_and_possessives():
    from cabin.agents.lc.grounding import _names
    assert _names("Mahindra offers a 5-year warranty") == {"mahindra"}
    assert _names("The scheme offers a warranty") == set()
    page = {norm_url(_PAGE): "Kisan loans are given to farmers by the cooperative bank."}
    assert supported(_c("The Kisan's loans are given to farmers.", _PAGE), page) is not None


def test_invented_acronym_dropped_despite_other_real_names():
    page = {norm_url(_PAGE): "SC and ST farmers in Tamil Nadu can apply under the SMAM tractor scheme."}
    c = _c("Eligibility for KUSAN includes SC, ST, small and marginal farmers, and women farmers in Tamil Nadu.", _PAGE)
    assert supported(c, page) is None
    assert supported(_c("Eligibility for SMAM includes SC, ST, and small farmers in Tamil Nadu.", _PAGE), page)


def test_invented_scheme_with_parenthetical_expansion_dropped():
    page = {norm_url(_PAGE): "Kisan Udyog Anchal offers help to small farmers in Tamil Nadu."}
    c = _c("The KUSAN scheme (Kisan Udyog Anchal) provides tractor subsidies in Tamil Nadu for small farmers.", _PAGE)
    assert supported(c, page) is None


def test_hyphenated_acronym_must_appear():
    page = {norm_url(_PAGE): "The PM scheme pays farmers in Tamil Nadu a yearly amount."}
    assert supported(_c("The PM-KUSAN scheme pays farmers in Tamil Nadu a yearly amount.", _PAGE), page) is None


def test_numeric_claim_verbs_pass_quality():
    for s in ("Dairy farmers earn about 30,000 rupees a month from two cows.",
              "Solar pumps reduce diesel spending by half for small farms.",
              "Swaraj 744 FE delivers 48 HP at the drawbar in field tests.",
              "Prices rose sharply after the GST change in 2025 for most models.",
              "Yields grow by 20 percent with drip irrigation in dry districts."):
        assert good_claim(s), s


def test_lakh_abbreviations():
    from cabin.agents.lc.grounding import numbers_in
    for s in ("7.5L", "Rs 7.5 L", "₹7.5L", "Rs 7.5 lakh"):
        assert numbers_in(s) == {"750000"}, s


META_CLAIMS = [
    ("The Government of Tamil Nadu Agriculture and Farmers Welfare Department provides a citizen charter and "
    "initiatives for farmers, but the document does not specify operating or maintenance costs of small tractors."),
    ("The Tamil Nadu Agricultural University page lists government subsidy projects but does not provide "
    "operating or maintenance cost data for small tractors."),
    ("The Tractorgyan page on tractor subsidy in India may list subsidy schemes but may not detail operating "
    "or maintenance costs of small tractors."),
]
KISAN = "The Kisan Tractor Subsidy Scheme launched in August 2021 provides 20-50% subsidy on tractor purchases."


def test_meta_claims_from_live_run_dropped():
    for text in META_CLAIMS:
        assert not good_claim(text)


def test_eligibility_and_place_facts_are_not_meta():
    kept = (
        "The scheme does not cover second-hand tractors.",
        "Farmers do not need to pay a fee for registration.",
        "Applicants who do not own land are ineligible for the subsidy.",
        "The source of the Kaveri is in Karnataka.",
        "The page limit for the application is 10 pages.",
        "Subsidy may include insurance cover for tractors.",
    )
    for text in kept:
        assert good_claim(text), text
    stats: dict = {}
    f = Findings(subtopic="x", claims=[Claim(text=t, sources=[Source(url="https://a.gov.in/p")]) for t in META_CLAIMS])
    assert vet(f, {"https://a.gov.in/p": "text"}, stats).claims == []
    assert stats["dropped_low_quality"] == 3
    assert good_claim(KISAN)


def test_low_only_source_is_unverified():
    from cabin.agents.lc.schemas import enforce_status
    c = enforce_status(Claim(text=KISAN, sources=[Source(url="https://www.scribd.com/document/1/g")]))
    assert c.status == "unverified" and c.sources[0].tier == "low"
    c = enforce_status(Claim(text=KISAN, sources=[Source(url="https://scribd.com/a"), Source(url="https://reddit.com/b")]))
    assert c.status == "unverified"


def test_official_plus_web_confirmed_and_tiers():
    from cabin.agents.lc.schemas import enforce_status
    c = enforce_status(Claim(text=KISAN, sources=[Source(url="https://cms.tn.gov.in/x"), Source(url="https://tractorjunction.com/y")]))
    assert c.status == "confirmed"
    assert [s.tier for s in c.sources] == ["official", "web"]
    c = enforce_status(Claim(text=KISAN, sources=[Source(url="https://scribd.com/a"), Source(url="https://medium.com/b")]))
    assert c.status == "unverified"
    c = enforce_status(Claim(text=KISAN, sources=[Source(url="https://scribd.com/a"), Source(url="https://tractorjunction.com/b")]))
    assert c.status == "confirmed"
    c = enforce_status(Claim(text=KISAN, sources=[Source(url="https://agri.gov.in/a", primary=True)]))
    assert c.status == "confirmed"


def test_section_confidence_ignores_unverified():
    from cabin.agents.lc.pipeline import _status_confidence
    u = Claim(text=KISAN, sources=[Source(url="https://scribd.com/a")], status="unverified")
    c = Claim(text=KISAN, sources=[Source(url="https://a.gov.in/a")], status="confirmed")
    assert _status_confidence([u]) == "low"
    assert _status_confidence([u, c]) == "high"


REAL_FACTS = [
    "The scheme does not cover second-hand tractors.",
    "Farmers do not need to pay a fee for registration.",
    "Applicants who do not own land are ineligible for the subsidy.",
    "The source of the Kaveri is in Karnataka.",
    "The page limit for the application is 10 pages.",
    "Subsidy may include insurance cover for tractors.",
    "The subsidy is not available for second-hand tractors.",
    "The scheme does not provide subsidy on imported tractors.",
    "Loans are not provided for tractors under 20 HP.",
]


def test_real_facts_with_negation_pass_quality():
    for text in REAL_FACTS:
        assert good_claim(text), text


def test_live_meta_claims_still_dropped_after_narrowing():
    for text in META_CLAIMS:
        assert not good_claim(text), text


def test_length_limit_retries_once_with_compact_findings():
    from types import SimpleNamespace
    from openai import LengthFinishReasonError

    requests = []

    async def invoke(messages, config=None):
        requests.append(messages)
        if len(requests) == 1:
            raise LengthFinishReasonError(completion=SimpleNamespace(usage=None))
        return {"subtopic": "Topic", "claims": [], "covered": False}

    model = SimpleNamespace(with_structured_output=lambda _: SimpleNamespace(ainvoke=invoke))
    msgs = [ToolMessage(content="Evidence", tool_call_id="t1")]
    assert not asyncio.run(rescue_findings(model, "Topic", msgs)).covered
    assert len(requests) == 2 and requests[0][1] == requests[1][1]
    assert "ONE claim" in requests[1][0][1]
