"""Web search for questions the documents can't answer (news, today's facts)."""
from dataclasses import dataclass
from typing import Protocol

import httpx


@dataclass
class WebResult:
    title: str
    url: str
    content: str


class WebSearch(Protocol):
    def search(self, query: str, max_results: int = 5) -> list[WebResult]: ...


class TavilySearch:
    """Tavily: a search API made for AI agents; it returns cleaned page text, not just links.
    Free tier available at tavily.com (needs an account and TAVILY_API_KEY)."""

    URL = "https://api.tavily.com/search"

    def __init__(self, api_key: str, http: httpx.Client | None = None):
        self.api_key = api_key
        self.http = http or httpx.Client(timeout=20)

    def search(self, query: str, max_results: int = 5) -> list[WebResult]:
        r = self.http.post(self.URL, headers={"Authorization": f"Bearer {self.api_key}"},
                           json={"query": query, "max_results": max_results})
        r.raise_for_status()
        return [WebResult(x.get("title", ""), x.get("url", ""), x.get("content", ""))
                for x in r.json().get("results", [])]


class FakeWebSearch:
    def search(self, query: str, max_results: int = 5) -> list[WebResult]:
        return [WebResult("Example news page", "https://example.com/news",
                          f"Example web result about: {query}. This text comes from a fake search engine.")]


def build_web_search(settings) -> WebSearch | None:
    if settings.web_search == "none":
        return None  # the agent simply doesn't get a web_search tool
    if settings.web_search == "fake":
        return FakeWebSearch()
    if settings.web_search == "tavily":
        if not settings.tavily_api_key:
            raise RuntimeError("WEB_SEARCH=tavily needs TAVILY_API_KEY")
        return TavilySearch(settings.tavily_api_key)
    raise RuntimeError(f"Unknown WEB_SEARCH {settings.web_search!r}; use none, fake or tavily")
