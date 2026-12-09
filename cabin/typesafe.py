"""Client for the TypeSafe System One endpoint: small typed judgments over text state."""
from __future__ import annotations

import logging

import httpx

from .guard import get_redactor, is_local_url

URL = "https://api.typesafe.ai/v1/systemone"
OPENROUTER_DECISIONS_URL = "https://openrouter.ai/api/alpha/decisions"
log = logging.getLogger("typesafe")


class TypeSafeError(Exception):
    """The call failed. The message never carries the state text or the key."""


def noul(instr: str) -> dict:
    return {"type": "noul", "instructions": instr}


def score(instr: str, levels: list[str]) -> dict:
    return {"type": "score", "instructions": instr, "criteria": list(levels)}


def choice(instr: str, options: dict[str, str]) -> dict:
    return {"type": "choice", "instructions": instr, "criteria": dict(options)}


def _normalize_model(model: str, *, for_openrouter: bool) -> str:
    clean = (model or "jev-latest").strip() or "jev-latest"
    if for_openrouter:
        return clean if "/" in clean else f"typesafe/{clean}"
    return clean.removeprefix("typesafe/")


def _normalize_answers(answers: dict) -> dict:
    """Ensure OpenRouter ``{value: bool, probability: float}`` noul answers also expose ``noul`` (P(True))."""
    out: dict = {}
    for k, v in answers.items():
        if (
            isinstance(v, dict)
            and "noul" not in v
            and isinstance(v.get("value"), bool)
            and isinstance(v.get("probability"), (int, float))
        ):
            p = float(v["probability"])
            out[k] = {**v, "noul": p if v["value"] else round(1.0 - p, 6)}
        else:
            out[k] = v
    return out


class TypeSafe:
    def __init__(
        self,
        http: httpx.AsyncClient,
        key: str | None,
        model: str = "jev-latest",
        timeout_s: float = 4.0,
        *,
        openrouter_key: str | None = None,
        fallback_model: str | None = None,
        ollama_base_url: str | None = None,
        ollama_model: str | None = None,
    ) -> None:
        self.http = http
        self._key = key or None
        self.model = model
        self.timeout_s = timeout_s
        self._openrouter_key = openrouter_key or None
        self.fallback_model = fallback_model or None
        self._ollama_url = f"{ollama_base_url.rstrip('/')}/v1/systemone" if ollama_base_url else None
        self._ollama_model = (ollama_model or "d3:4b").strip() or "d3:4b"

    @property
    def available(self) -> bool:
        return bool(self._ollama_url or self._key or self._openrouter_key)

    async def _post(
        self,
        url: str,
        key: str | None,
        model: str,
        state_payload,
        questions: dict[str, dict],
        *,
        for_openrouter: bool,
    ) -> dict[str, dict]:
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        if for_openrouter:
            headers["HTTP-Referer"] = "https://elevatics.ai/cabin-assistant"
            headers["X-Title"] = "Cabin Assistant"
        body = {"model": model, "state": state_payload, "questions": questions}
        try:
            r = await self.http.post(url, json=body, headers=headers, timeout=self.timeout_s)
            r.raise_for_status()
            answers = r.json().get("answers")
        except httpx.TimeoutException as e:
            raise TypeSafeError("TypeSafe timed out") from e
        except httpx.HTTPStatusError as e:
            raise TypeSafeError(f"TypeSafe HTTP {e.response.status_code}") from None
        except (httpx.HTTPError, ValueError, AttributeError) as e:
            raise TypeSafeError(f"TypeSafe call failed: {type(e).__name__}") from None
        if not isinstance(answers, dict):
            raise TypeSafeError("TypeSafe reply had no answers")
        return _normalize_answers(answers) if for_openrouter else answers

    async def ask(self, state: str | dict, questions: dict[str, dict]) -> dict[str, dict]:
        raw_model = (self.model or "jev-latest").strip() or "jev-latest"
        candidates: list[tuple[str, str | None, str, bool, bool]] = []
        if self._ollama_url:
            candidates.append((self._ollama_url, None, self._ollama_model, False, is_local_url(self._ollama_url)))
        if "/" in raw_model and self._openrouter_key:
            candidates.append((OPENROUTER_DECISIONS_URL, self._openrouter_key, raw_model, True, False))
            if self._key and raw_model.startswith("typesafe/"):
                candidates.append((URL, self._key, "jev-latest", False, False))
            if self.fallback_model:
                fb_model = _normalize_model(self.fallback_model, for_openrouter=True)
                if fb_model != raw_model:
                    candidates.append((OPENROUTER_DECISIONS_URL, self._openrouter_key, fb_model, True, False))
        else:
            if self._key:
                candidates.append((URL, self._key, _normalize_model(raw_model, for_openrouter=False), False, False))
            elif self._openrouter_key:
                candidates.append((OPENROUTER_DECISIONS_URL, self._openrouter_key,
                                   _normalize_model(raw_model, for_openrouter=True), True, False))
            if self._openrouter_key and self.fallback_model:
                fb_model = _normalize_model(self.fallback_model, for_openrouter=True)
                if not candidates or not candidates[-1][3] or candidates[-1][2] != fb_model:
                    candidates.append((OPENROUTER_DECISIONS_URL, self._openrouter_key, fb_model, True, False))
        if not candidates:
            raise TypeSafeError("TypeSafe key not set")
        redacted_state = None
        last_err: TypeSafeError | None = None
        for idx, (url, key, model, is_or, bypass_pii) in enumerate(candidates):
            if bypass_pii:
                payload = state
            else:
                if redacted_state is None:
                    redacted_state = get_redactor().redact_obj(state)
                payload = redacted_state
            try:
                return await self._post(url, key, model, payload, questions, for_openrouter=is_or)
            except TypeSafeError as exc:
                last_err = exc
                if idx + 1 < len(candidates):
                    log.warning("decision model %s failed (%s); falling back", model, exc)
        assert last_err is not None
        raise last_err
