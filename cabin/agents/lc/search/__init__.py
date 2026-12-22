"""Search-provider client: Tavily, Exa and Keenable behind one interface."""
import asyncio
import re
import logging
import time

import httpx

from .base import (
    MAX_URLS,
    Hit,
    Page,
    ProviderError,
    clean_hits,
    domain_list,
    tavily_country,
)
from .costs import (
    EXA_AGENT_CREDITS,
    EXA_AGENT_LOW,
    TAVILY_RESEARCH_CREDITS,
    TAVILY_RESEARCH_DEFAULT,
    CostLedger,
)
from .exa import Exa
from .keenable import Keenable
from .tavily import Tavily

log = logging.getLogger("nova.cabin.search")

__all__ = ["CostLedger", "Hit", "Page", "ProviderError", "SearchClient"]

DEFAULT_EXCLUDE = "youtube.com,olx.in,quora.com,reddit.com"
DEFAULT_PREFER = {"india": "gov.in,nic.in"}


def article_body(raw):
    """Drop navigation, citation controls and standalone abstract sections."""
    lines = []
    abstract = False
    for line in raw.splitlines():
        line = line.strip()
        heading = line.lstrip("# ").lower()
        if heading in {"abstract", "abstract:"}:
            abstract = True
            continue
        if line.startswith("#") or heading in {"introduction", "methods", "results", "discussion"}:
            abstract = False
        if abstract or re.match(r"^(skip to|sign in|log in|cookies?|navigation|menu|abstract:|subscribe|share this|all rights reserved)", heading):
            continue
        if len(line.split()) >= 8 and line.count("](") < 3:
            lines.append(line)
    return "\n".join(lines)


class SearchClient:
    def __init__(self, cfg, http: httpx.AsyncClient, ledger: CostLedger, *, retry_cap: float = 5.0,
                 poll_interval: float = 3.0, poll_limit: float = 90.0):
        self._fetch_lock = asyncio.Lock()
        self._pages = {}
        self.full = cfg.get("RESEARCH_PIPELINE") == "langchain"
        self.http, self.ledger = http, ledger
        self.retry_cap, self.poll_interval, self.poll_limit = retry_cap, poll_interval, poll_limit
        self.failed_urls: list[str] = []
        self.degraded: list[str] = []
        self.calls: dict[str, int] = {}
        billing = (cfg.get("SEARCH_BILLING") or "").strip().lower()
        if billing in ("free", "paid"):
            ledger.billing = billing
        self.prefer_domains = domain_list(cfg.get("RESEARCH_PREFER_DOMAINS") or "")
        raw_ex = (cfg.get("RESEARCH_EXCLUDE_DOMAINS") or "").strip()
        self.exclude_domains = [] if raw_ex.lower() == "none" else domain_list(raw_ex or DEFAULT_EXCLUDE)
        tk, ek = cfg.get("TAVILY_API_KEY"), cfg.get("EXA_API_KEY")
        self.tavily = Tavily(tk, http, ledger, self._post, self._nap) if tk else None
        self.exa = Exa(ek, http, ledger, self._post, self._nap) if ek else None
        self.keenable = Keenable(cfg.get("KEENABLE_API_KEY") or "", http, ledger, self._post)

    async def _nap(self, deadline):
        left = deadline - time.monotonic()
        if left <= 0:
            raise ProviderError("delegate", 0)
        await asyncio.sleep(min(self.poll_interval, left))

    async def _post(self, provider, url, *, method="POST", timeout=10, deadline=None, **kw):
        def budget():
            if deadline is None:
                return timeout
            left = deadline - time.monotonic()
            if left <= 0:
                raise ProviderError(provider, 0)
            return min(timeout, left)

        async def once():
            try:
                return await asyncio.wait_for(self.http.request(method, url, timeout=timeout, **kw), budget())
            except TimeoutError:
                raise ProviderError(provider, 0) from None

        r = await once()
        if r.status_code == 429:
            try:
                wait = float(r.headers.get("Retry-After", "1"))
            except ValueError:
                wait = 1.0
            if wait > self.retry_cap:
                raise ProviderError(provider, 429)
            await asyncio.sleep(max(0.0, wait))
            r = await once()
        if r.status_code >= 400:
            log.warning("%s status %s", provider, r.status_code)
            raise ProviderError(provider, r.status_code)
        return r

    def _usable(self, p) -> bool:
        return p is not None and (p is self.keenable or not self.ledger.search_over())

    async def _failover(self, providers, op, cost: float = 0.0, credits: float = 0.0):
        for p in providers:
            if not self._usable(p) or ((cost or credits) and p is not self.keenable
                                       and not self.ledger.can_afford(cost, credits)):
                continue
            self.calls[p.name] = self.calls.get(p.name, 0) + 1
            try:
                out = await op(p)
            except ProviderError as e:
                self.degraded.append(p.name if p.name != "delegate" else e.provider)
                continue
            except (httpx.HTTPError, ValueError, KeyError, AttributeError, TypeError) as e:
                log.warning("%s error %s", p.name, type(e).__name__)
                self.degraded.append(p.name)
                continue
            if out:
                return out
        return None

    async def search(self, query: str, *, country: str = "", news: bool = False, k: int = 5) -> list[Hit]:
        prefer = self.prefer_domains or domain_list(DEFAULT_PREFER.get(tavily_country(country), ""))
        exclude = self.exclude_domains

        async def op(p):
            return clean_hits(await p.search(query, country, news, k, prefer=prefer, exclude=exclude), exclude)
        if self.full:
            async with self._fetch_lock:
                if not self.ledger.can_afford(.05, 6):
                    return []
                batches = await asyncio.gather(*(self._failover([p], op) for p in (self.exa, self.tavily)))
                hits = {}
                for pair in zip(*(list(batch or []) + [None] * k for batch in batches)):
                    for hit in pair:
                        if hit and hit.url not in hits and len(hits) < k:
                            hits[hit.url] = hit
                pages = await self._extract_pages(list(hits), query)
                return [Hit(p.url, hits[p.url].title, p.content, hits[p.url].date, p.provider)
                        for p in pages if p.url in hits]
        return await self._failover([self.tavily, self.exa, self.keenable], op) or []

    async def extract(self, urls: list[str], query: str = "") -> list[Page]:
        if self.full:
            async with self._fetch_lock:
                return await self._extract_pages(urls, query)
        return await self._extract_pages(urls, query)

    async def _extract_pages(self, urls, query):
        self.failed_urls = []
        wanted = list(dict.fromkeys(urls[:MAX_URLS]))
        urls = [url for url in wanted if url not in self._pages]
        if self.full and not urls:
            return [self._pages[u] for u in wanted]
        if self.full and urls:
            async def read(p):
                pages = await p.extract(urls, "", [])
                return [Page(page.url, text, p.name) for page in pages
                        if len(text := article_body(page.content)) >= 180]
            if not self.ledger.can_afford(.01 * len(urls), 2 * ((len(urls)+4)//5)):
                return [self._pages[u] for u in wanted if u in self._pages]
            batches = await asyncio.gather(*(self._failover([p], read)
                                             for p in (self.exa, self.tavily)))
            best = {}
            for pages in batches:
                for page in pages or []:
                    if page.url not in best or len(page.content) > len(best[page.url].content):
                        best[page.url] = page
            self.failed_urls = [url for url in urls if url not in best]
            self._pages.update(best)
            return [self._pages[u] for u in wanted if u in self._pages]
        out = await self._failover([self.tavily, self.exa, self.keenable],
                                   lambda p: p.extract(urls, query, self.failed_urls))
        return out or []

    async def map_site(self, url: str, instructions: str = "") -> list[str]:
        out = await self._failover([self.tavily], lambda p: p.map_site(url, instructions))
        return out or []

    async def crawl_site(self, url: str, instructions: str = "", limit: int = 10) -> list[Page]:
        out = await self._failover([self.tavily], lambda p: p.crawl_site(url, instructions, limit))
        return out or []

    async def delegate(self, question: str, schema: dict) -> dict:
        deadline = time.monotonic() + self.poll_limit
        for p, cost, credits in ((self.exa, EXA_AGENT_LOW, EXA_AGENT_CREDITS),
                                 (self.tavily, TAVILY_RESEARCH_DEFAULT, TAVILY_RESEARCH_CREDITS)):
            if time.monotonic() >= deadline:
                break
            out = await self._failover(
                [p], lambda q: (q.delegate(question, schema, deadline) if q is self.exa
                                else q.research(question, schema, deadline)), cost, credits)
            if out:
                return out
        return {}
