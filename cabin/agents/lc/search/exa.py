import httpx

from .base import (
    CONTENT_CAP,
    PAGE_CAP,
    Hit,
    Page,
    ProviderError,
    clean_hits,
    num,
    rows,
    s,
)
from .costs import (
    EXA_AGENT_CREDITS,
    EXA_AGENT_LOW,
    EXA_CONTENTS_PAGE,
    EXA_CONTENTS_PAGE_CREDITS,
    EXA_SEARCH,
    EXA_SEARCH_CREDITS,
)

BASE = "https://api.exa.ai"


class Exa:
    name = "exa"

    def __init__(self, key: str, http: httpx.AsyncClient, ledger, post, sleep=None):
        self.key, self.http, self.ledger, self._post, self._sleep = key, http, ledger, post, sleep

    def _h(self):
        return {"x-api-key": self.key}

    async def search(self, query, country, news, k, prefer=(), exclude=()) -> list[Hit]:
        body = {"query": query, "numResults": k, "type": "auto",
                "contents": {"text": {"maxCharacters": CONTENT_CAP}}}
        if news:
            body["category"] = "news"
        if exclude:
            body["excludeDomains"] = list(exclude)
        r = await self._post(self.name, f"{BASE}/search", json=body, timeout=10, headers=self._h())
        self.ledger.charge(EXA_SEARCH, EXA_SEARCH_CREDITS, "exa search")
        return clean_hits([Hit(s(x.get("url")), s(x.get("title")), s(x.get("text"))[:CONTENT_CAP],
                               s(x.get("publishedDate")), self.name) for x in rows(r.json())], exclude)

    async def extract(self, urls, query, failed: list) -> list[Page]:
        r = await self._post(self.name, f"{BASE}/contents", json={"urls": urls, "text": {"maxCharacters": 10000}},
                             timeout=10, headers=self._h())
        pages = [Page(s(x.get("url")), s(x.get("text"))[:PAGE_CAP], self.name)
                 for x in rows(r.json()) if s(x.get("url")) and s(x.get("text"))]
        self.ledger.charge(EXA_CONTENTS_PAGE * len(urls), EXA_CONTENTS_PAGE_CREDITS * len(urls), "exa contents")
        got = {p.url for p in pages}
        failed.extend(u for u in urls if u not in got)
        return pages

    async def delegate(self, question, schema, deadline) -> dict:
        r = await self._post(self.name, f"{BASE}/agent/runs", timeout=10, headers=self._h(), deadline=deadline,
                             json={"query": question, "outputSchema": schema, "effort": "low"})
        body = r.json()
        rid = body.get("id") if isinstance(body, dict) else None
        if not rid:
            raise ProviderError(self.name, 0)
        self.ledger.charge(EXA_AGENT_LOW, EXA_AGENT_CREDITS, "exa agent")
        while True:
            g = await self._post(self.name, f"{BASE}/agent/runs/{rid}", method="GET", timeout=10,
                                 headers=self._h(), deadline=deadline)
            d = g.json() if isinstance(g.json(), dict) else {}
            st = d.get("status")
            if st == "completed":
                cd = d.get("costDollars")
                total = num(cd.get("total")) if isinstance(cd, dict) else 0.0
                if total > EXA_AGENT_LOW:
                    self.ledger.charge(total - EXA_AGENT_LOW, (total - EXA_AGENT_LOW) / EXA_SEARCH * EXA_SEARCH_CREDITS,
                                       "exa agent extra")
                out = d.get("output") if isinstance(d.get("output"), dict) else {}
                return {"structured": out.get("structured"), "text": s(out.get("text")),
                        "grounding": out.get("grounding") if isinstance(out.get("grounding"), list) else [],
                        "provider": self.name}
            if st in ("failed", "cancelled"):
                raise ProviderError(self.name, 0)
            await self._sleep(deadline)
