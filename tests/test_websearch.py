import json

import httpx

from app.websearch import TavilySearch


def test_tavily_sends_key_in_header_and_parses_results():
    seen = {}

    def handler(request: httpx.Request):
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"results": [
            {"title": "T", "url": "https://a.example", "content": "C", "score": 0.9}]})

    web = TavilySearch("secret", http=httpx.Client(transport=httpx.MockTransport(handler)))
    results = web.search("redmond weather", max_results=3)
    assert seen == {"auth": "Bearer secret", "body": {"query": "redmond weather", "max_results": 3}}
    assert [(r.title, r.url, r.content) for r in results] == [("T", "https://a.example", "C")]
