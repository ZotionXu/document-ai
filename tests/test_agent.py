import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.agent import Agent
from app.config import Settings
from app.main import create_app
from app.providers import FakeEmbedder, OpenAIChat, TextDelta, ToolCall
from app.store import Store

SAMPLE = Path(__file__).parent.parent / "samples" / "northwind-handbook.md"
BASE = Settings(provider="fake", openai_api_key=None, chat_model="", embed_model="",
                data_dir=Path("."), chunk_size=300, chunk_overlap=50, min_score=0.1)


def make_client(tmp_path, **overrides):
    return TestClient(create_app(replace(BASE, data_dir=tmp_path, **overrides)))


def chat_events(client, question, **extra):
    """Call /api/chat and parse the Server-Sent Events into a list of dicts."""
    with client.stream("POST", "/api/chat", json={"question": question, **extra}) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        body = "".join(r.iter_text())
    return [json.loads(block[len("data: "):]) for block in body.strip().split("\n\n")]


def test_agent_searches_documents_then_streams_a_cited_answer(tmp_path):
    with make_client(tmp_path) as c:
        c.post("/api/documents", files={"file": ("handbook.md", SAMPLE.read_bytes())})
        events = chat_events(c, "How many days of paid time off per year?")
    kinds = [e["type"] for e in events]
    assert kinds[:2] == ["tool_call", "tool_result"]
    assert events[0]["name"] == "search_documents"
    assert kinds.count("token") > 1  # the answer arrived in several pieces
    assert kinds[-1] == "done"
    done = events[-1]
    assert done["answer"] == "".join(e["text"] for e in events if e["type"] == "token")
    assert "[1]" in done["answer"]
    top = done["sources"][0]
    assert top["kind"] == "document" and top["cited"] and "20 days" in top["text"]
    assert done["timings_ms"]["first_token"] is not None


def test_agent_uses_web_search_for_news(tmp_path):
    with make_client(tmp_path, web_search="fake") as c:
        events = chat_events(c, "What is the latest news about Redmond?")
    assert events[0] == {"type": "tool_call", "name": "web_search",
                         "arguments": {"query": "What is the latest news about Redmond?"}}
    done = events[-1]
    assert done["sources"][0]["kind"] == "web"
    assert done["sources"][0]["url"] == "https://example.com/news"


def test_web_search_not_offered_when_turned_off(tmp_path):
    with make_client(tmp_path, web_search="none") as c:
        events = chat_events(c, "What is the latest news?")
    assert events[0]["name"] == "search_documents"


def test_chat_rejects_empty_question(tmp_path):
    with make_client(tmp_path) as c:
        assert c.post("/api/chat", json={"question": "  "}).status_code == 422


class AlwaysCallsTools:
    """A badly behaved model that never stops asking for tools."""

    def __init__(self):
        self.tools_seen = []

    def stream(self, messages, tools):
        self.tools_seen.append(len(tools))
        if tools:
            yield ToolCall(f"c{len(self.tools_seen)}", "search_documents", {"query": "x"})
        else:
            yield TextDelta("Final answer.")


def test_agent_stops_after_max_steps(tmp_path):
    model = AlwaysCallsTools()
    agent = Agent(Store(tmp_path / "db"), FakeEmbedder(), model, max_steps=3)
    events = list(agent.run("q"))
    assert model.tools_seen == [1, 1, 0]  # last turn gets no tools, so it must answer
    assert events[-1]["answer"] == "Final answer."


class BrokenWeb:
    def search(self, query, max_results=5):
        raise TimeoutError("search took too long")


def test_failing_tool_does_not_crash_the_answer(tmp_path):
    class UsesWebOnce:
        def stream(self, messages, tools):
            if messages[-1]["role"] == "user":
                yield ToolCall("c1", "web_search", {"query": "x"})
            else:
                assert "Error: the tool failed" in messages[-1]["content"]
                yield TextDelta("I couldn't search the web.")

    agent = Agent(Store(tmp_path / "db"), FakeEmbedder(), UsesWebOnce(), web=BrokenWeb())
    events = list(agent.run("q"))
    assert events[1] == {"type": "tool_result", "name": "web_search", "count": 0}
    assert events[-1]["answer"] == "I couldn't search the web."


def test_unknown_tool_and_missing_query_are_reported_to_the_model(tmp_path):
    agent = Agent(Store(tmp_path / "db"), FakeEmbedder(), None)
    assert agent._run_tool(ToolCall("1", "delete_everything", {"query": "x"}), [], None)[0].startswith("Error")
    assert agent._run_tool(ToolCall("1", "search_documents", {}), [], None)[0].startswith("Error")


def _chunk(content=None, tool_calls=None):
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=content, tool_calls=tool_calls))])


def _tc(index, id=None, name=None, args=None):
    return SimpleNamespace(index=index, id=id, function=SimpleNamespace(name=name, arguments=args))


def test_openai_stream_reassembles_tool_call_pieces():
    chunks = [
        _chunk(tool_calls=[_tc(0, id="call_a", name="search_documents", args="")]),
        _chunk(tool_calls=[_tc(0, args='{"que')]),
        _chunk(tool_calls=[_tc(0, args='ry": "pto"}')]),
        _chunk(content="Hi"),
        SimpleNamespace(choices=[]),  # usage-only chunk at the end
    ]
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: iter(chunks))))
    events = list(OpenAIChat(client, "m").stream([{"role": "user", "content": "q"}], [{"x": 1}]))
    assert events == [TextDelta("Hi"), ToolCall("call_a", "search_documents", {"query": "pto"})]
