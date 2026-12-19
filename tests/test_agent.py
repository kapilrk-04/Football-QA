"""The LLM tool-calling loop, driven by a scripted stand-in for the OpenAI client."""
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.agent import FootballAgent, render_markdown, route_keywords

REPO = Path(__file__).resolve().parent.parent


def tool_call(i, name, args):
    raw = args if isinstance(args, str) else json.dumps(args)
    return SimpleNamespace(id=f"call_{i}", function=SimpleNamespace(name=name, arguments=raw))


def reply(content=None, calls=None):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=calls))])


class FakeClient:
    """Returns the scripted replies in order and records every request."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(json.loads(json.dumps(kwargs, default=str)))
        if isinstance(self.replies[0], Exception):
            raise self.replies.pop(0)
        return self.replies.pop(0)


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    path = tmp_path_factory.mktemp("db") / "match_db.sqlite3"
    shutil.copy(REPO / "match_db.sqlite3", path)
    return str(path)


def tool_messages(request):
    return [m for m in request["messages"] if m["role"] == "tool"]


def test_single_tool_call_then_answer(db):
    client = FakeClient(
        reply(calls=[tool_call(1, "team_record", {"team": "Arsenal", "season": "2003-2004"})]),
        reply("Arsenal went unbeaten: 26 wins, 12 draws."),
    )
    out = FootballAgent(db_file=db, client=client).ask("How did Arsenal do in 2003-04?")
    assert out.answer == "Arsenal went unbeaten: 26 wins, 12 draws." and out.mode == "llm"
    assert out.tool_calls[0].result["losses"] == 0

    first, second = client.requests
    assert first["tool_choice"] == "auto" and len(first["tools"]) == 12
    assert "Today is" in first["messages"][0]["content"] and "premier-league results 1993" in first["messages"][0]["content"]
    sent = json.loads(tool_messages(second)[0]["content"])
    assert sent["result"]["points"] == 90 and "guidance" in sent


def test_parallel_calls_and_guidance_sent_once(db):
    client = FakeClient(
        reply(calls=[
            tool_call(1, "team_record", {"team": "Arsenal", "season": "2003-2004"}),
            tool_call(2, "team_record", {"team": "Chelsea", "season": "2003-2004"}),
        ]),
        reply("Arsenal 90, Chelsea 79."),
    )
    out = FootballAgent(db_file=db, client=client).ask("Compare Arsenal and Chelsea in 2003-04")
    assert [c.result["points"] for c in out.tool_calls] == [90, 79]
    msgs = [json.loads(m["content"]) for m in tool_messages(client.requests[1])]
    assert ["guidance" in m for m in msgs] == [True, False]
    assert [m["tool_call_id"] for m in tool_messages(client.requests[1])] == ["call_1", "call_2"]


def test_model_sees_error_and_retries(db):
    client = FakeClient(
        reply(calls=[tool_call(1, "team_record", {"team": "Manchester Untied"})]),
        reply(calls=[tool_call(2, "team_record", {"team": "Man United", "season": "2012-2013"})]),
        reply("89 points."),
    )
    out = FootballAgent(db_file=db, client=client).ask("Man Utd 2012-13 points?")
    assert "did you mean Man United" in out.tool_calls[0].result["error"]
    assert out.tool_calls[1].result["points"] == 89 and out.answer == "89 points."


def test_malformed_arguments_do_not_crash(db):
    client = FakeClient(reply(calls=[tool_call(1, "team_record", "{team:")]), reply("Sorry."))
    out = FootballAgent(db_file=db, client=client).ask("?")
    assert "not valid JSON" in out.tool_calls[0].result["error"] and out.answer == "Sorry."


def test_step_limit_forces_a_final_answer(db):
    loop = [reply(calls=[tool_call(i, "team_form", {"team": "Arsenal"})]) for i in range(2)]
    client = FakeClient(*loop, reply("Here is what I found."))
    out = FootballAgent(db_file=db, client=client, max_steps=2).ask("Arsenal form?")
    assert out.answer == "Here is what I found." and len(out.tool_calls) == 2
    assert [r["tool_choice"] for r in client.requests] == ["auto", "auto", "none"]


def test_history_is_passed_as_plain_messages(db):
    client = FakeClient(reply("Chelsea were second."))
    history = [
        {"role": "user", "content": "Who won the 2003-04 Premier League?"},
        {"role": "assistant", "content": [{"type": "text", "text": "Arsenal."}]},
    ]
    FootballAgent(db_file=db, client=client).ask("And who was second?", history)
    roles = [(m["role"], m["content"]) for m in client.requests[0]["messages"][1:]]
    assert roles == [
        ("user", "Who won the 2003-04 Premier League?"),
        ("assistant", "Arsenal."),
        ("user", "And who was second?"),
    ]


def test_api_failure_falls_back_to_keywords(db):
    client = FakeClient(RuntimeError("rate limited"))
    out = FootballAgent(db_file=db, client=client).ask("Premier League table 2003-2004")
    assert out.mode == "keyword" and "language model is unavailable" in out.answer
    assert out.tool_calls[0].name == "league_table" and "Arsenal" in out.answer


@pytest.mark.parametrize("question,name,args", [
    ("Premier League table 2003-2004", "league_table", {"league": "premier-league", "season": "2003-2004"}),
    ("Serie A standings 2010", "league_table", {"league": "serie-a", "season": "2009-2010"}),
    ("Arsenal vs Chelsea head to head", "head_to_head", {"team1": "Arsenal", "team2": "Chelsea"}),
    ("Liverpool biggest win", "match_search", {"team": "Liverpool", "team_result": "win", "sort": "biggest_margin", "limit": 5}),
    ("Arsenal recent form", "team_form", {"team": "Arsenal"}),
    ("How many shots do Man City take?", "team_stats", {"team": "Man City"}),
    ("Which referee gives the most cards in the premier league?", "referee_stats", {"league": "premier-league"}),
    ("Tell me about Barcelona", "team_record", {"team": "Barcelona"}),
    ("Goals per game in the Bundesliga", "league_stats", {"league": "bundesliga"}),
])
def test_keyword_routes(question, name, args):
    teams = ["Arsenal", "Chelsea", "Liverpool", "Man City", "Barcelona"]
    assert route_keywords(question, teams) == (name, args)


def test_render_markdown_table_and_error():
    md = render_markdown({"period": "x", "rows": [{"team": "A", "points": 3}, {"team": "B", "points": 1}]})
    assert "- **period**: x" in md and "| team | points |" in md and "| B | 1 |" in md
    assert render_markdown({"error": "boom"}) == "⚠️ boom"
