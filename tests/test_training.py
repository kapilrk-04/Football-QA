"""The pieces for moving to a small model: text tool calls, traces and
feedback, synthetic questions, grading and the SFT dataset."""
import json
import shutil
import sys
from pathlib import Path

import pytest

from core.agent import FootballAgent, parse_text_tool_calls
from core.llm import describe_backend, make_client
from core.skills import SkillContext, SkillRegistry
from core.traces import TraceLogger, iter_traces, load_feedback
from training.grading import Grader
from training.sft import build_records, to_chat_messages
from training.synth import TEMPLATES, generate

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_agent import FakeClient, reply, tool_call  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
SKILLS = SkillRegistry.load().skills


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    path = tmp_path_factory.mktemp("db") / "match_db.sqlite3"
    shutil.copy(REPO / "match_db.sqlite3", path)
    return str(path)


@pytest.fixture(scope="module")
def grader(db):
    return Grader(SkillContext(db_file=db))


# --- tool calls written as text ----------------------------------------------

@pytest.mark.parametrize("text", [
    '<tool_call>\n{"name": "team_form", "arguments": {"team": "Arsenal"}}\n</tool_call>',
    '{"name": "team_form", "arguments": {"team": "Arsenal"}}',
    '[TOOL_CALLS] [{"name": "team_form", "arguments": {"team": "Arsenal"}}]',
    '```json\n{"name": "team_form", "parameters": {"team": "Arsenal"}}\n```',
    '<tool_call>{"name": "team_form", "arguments": {"team": "Arsenal"}}',  # unterminated
])
def test_text_tool_call_formats(text):
    calls, rest = parse_text_tool_calls(text, SKILLS)
    assert [(name, json.loads(args)) for _, name, args in calls] == [("team_form", {"team": "Arsenal"})]
    assert rest == ""


def test_text_tool_calls_leave_answers_alone():
    for text in ["Arsenal won 26 games.", '{"points": 90}', '{"name": "not_a_skill", "arguments": {}}', "<tool_call>{oops</tool_call>"]:
        calls, rest = parse_text_tool_calls(text, SKILLS)
        assert calls == [] and rest == text


def test_agent_runs_tool_call_written_as_text(db):
    client = FakeClient(
        reply('Let me check.\n<tool_call>\n{"name": "team_record", "arguments": {"team": "Arsenal", "season": "2003-2004"}}\n</tool_call>'),
        reply("90 points."),
    )
    out = FootballAgent(db_file=db, client=client).ask("Arsenal points 2003-04?")
    assert out.answer == "90 points." and out.tool_calls[0].result["points"] == 90
    assistant = client.requests[1]["messages"][-2]
    assert assistant["content"] == "Let me check." and assistant["tool_calls"][0]["function"]["name"] == "team_record"
    # The whole conversation is kept for training, ending with the answer.
    assert [m["role"] for m in out.messages] == ["system", "user", "assistant", "tool", "assistant"]
    assert out.messages[-1]["content"] == "90 points."


# --- client configuration ----------------------------------------------------

def _no_keys(monkeypatch):
    for var in ("OPENAI_API_KEY", "FOOTQA_LLM_API_KEY", "OPENROUTER_API_KEY", "FOOTQA_LLM_BASE_URL", "FOOTQA_MODEL", "FOOTQA_LLM_EXTRA_BODY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(REPO / "tests")  # no config.json here


def test_client_for_self_hosted_server_needs_no_key(monkeypatch):
    import core.llm

    _no_keys(monkeypatch)
    monkeypatch.setattr(core.llm, "BASE_URL", core.llm.OPENROUTER_URL)
    assert make_client() is None  # OpenRouter without a key: keyword mode
    monkeypatch.setattr(core.llm, "BASE_URL", None)
    assert make_client() is None  # OpenAI without a key
    client = make_client(base_url="http://localhost:11434/v1")
    assert str(client.base_url).startswith("http://localhost:11434/v1")
    assert describe_backend("qwen3", "http://localhost:11434/v1") == "qwen3 via http://localhost:11434/v1"


# --- traces and feedback -----------------------------------------------------

def test_trace_and_feedback_round_trip(db, tmp_path):
    client = FakeClient(reply(calls=[tool_call(1, "team_form", {"team": "Arsenal"})]), reply("Good form."))
    result = FootballAgent(db_file=db, client=client, model="m").ask("Arsenal form?")
    tracer = TraceLogger(str(tmp_path))
    trace_id = tracer.log("Arsenal form?", result, latency_s=1.234, backend="m (OpenAI)")
    tracer.feedback(trace_id, 1)
    tracer.feedback(trace_id, -1)  # changed their mind: latest wins
    (trace,) = list(iter_traces(str(tmp_path)))
    assert trace["id"] == trace_id and trace["answer"] == "Good form." and trace["model"] == "m"
    assert trace["tool_calls"] == [{"name": "team_form", "arguments": {"team": "Arsenal"}, "error": None}]
    assert load_feedback(str(tmp_path)) == {trace_id: -1}


def test_keyword_answers_are_not_traced(db, tmp_path):
    result = FootballAgent(db_file=db, client=None).ask("Arsenal form")
    assert TraceLogger(str(tmp_path)).log("Arsenal form", result) is None
    assert list(iter_traces(str(tmp_path))) == []


def test_tracing_is_off_without_env(monkeypatch):
    monkeypatch.delenv("FOOTQA_TRACE_DIR", raising=False)
    assert TraceLogger.from_env() is None


# --- synthetic questions -----------------------------------------------------

def test_generated_questions_cover_every_skill_and_split(db):
    items = generate(SkillContext(db_file=db), per_template=4, seed=3)
    assert {i["split"] for i in items} == {"train", "test"}
    gold_skills = {c["name"] for i in items for c in i["gold"]}
    assert gold_skills == set(SKILLS) - {"sql_query"}
    assert any(i["gold"] == [] for i in items)
    assert len({i["id"] for i in items}) == len(items)
    assert all("{" not in i["question"] for i in items)
    # Same seed, same questions.
    assert items == generate(SkillContext(db_file=db), per_template=4, seed=3)


def test_every_template_has_a_test_phrasing():
    assert all(len(t.phrasings) >= 3 for t in TEMPLATES)


def test_gold_calls_run_and_grade_as_correct(db, grader):
    ctx = SkillContext(db_file=db)
    registry = SkillRegistry.load()

    def concrete(v):
        if isinstance(v, dict) and "any_of" in v:
            return v["any_of"][0]
        if isinstance(v, dict) and "year" in v:
            return f"{v['year']}-01-01"
        return v

    for item in generate(ctx, per_template=3, seed=5):
        predicted = []
        for call in item["gold"]:
            args = {k: concrete(v) for k, v in call["args"].items() if concrete(v) is not None}
            result = registry.call(call["name"], json.dumps(args), ctx)
            if call["name"] != "upcoming_fixtures":  # no fixture data in the test DB
                assert "error" not in result, (item["question"], result)
            predicted.append((call["name"], args))
        assert grader.grade(predicted, item["gold"])["args_ok"], item


# --- grading -----------------------------------------------------------------

GOLD_TABLE = [{"name": "league_table", "args": {"league": "premier-league", "season": "2003-2004"}}]


@pytest.mark.parametrize("pred, tool_ok, args_ok", [
    ([("league_table", {"league": "premier-league", "season": "2003/04"})], True, True),
    ([("league_table", {"league": "premier-league", "start_date": "2003-08-16", "end_date": "2004-05-15"})], True, True),
    ([("league_table", {"league": "premier-league", "season": "2003-2004", "end_date": "2004-05-30"})], True, True),
    ([("league_table", {"league": "premier-league", "season": "2003-2004", "venue": "all", "top_n": 4})], True, True),
    ([("league_table", {"league": "premier-league", "season": "2003-2004", "venue": "home"})], True, False),
    ([("league_table", {"league": "la-liga", "season": "2003-2004"})], True, False),
    ([("league_table", {"league": "premier-league", "season": "2004-2005"})], True, False),
    ([("league_table", {"league": "premier-league", "season": "2003-2004"}), ("list_teams", {})], False, False),
    ([("sql_query", {"sql": "SELECT 1"})], False, False),
    ([], False, False),
])
def test_grading_league_table(grader, pred, tool_ok, args_ok):
    assert grader.grade(pred, GOLD_TABLE) == {"tool_ok": tool_ok, "args_ok": args_ok}


def test_grading_teams_by_meaning(grader):
    gold = [{"name": "head_to_head", "args": {"team1": "Man United", "team2": "Tottenham", "start_date": {"year": 2010}}}]
    assert grader.grade([("head_to_head", {"team1": "spurs", "team2": "manchester united", "start_date": "2010-07-01"})], gold)["args_ok"]
    assert not grader.grade([("head_to_head", {"team1": "spurs", "team2": "Man City", "start_date": "2010-07-01"})], gold)["args_ok"]
    assert not grader.grade([("head_to_head", {"team1": "spurs", "team2": "manchester united", "start_date": "2011-01-01"})], gold)["args_ok"]
    # Adding the teams' own league is harmless; another league is not.
    assert grader.grade([("head_to_head", {"team1": "Man United", "team2": "Tottenham", "start_date": "2010-01-01", "league": "premier-league"})], gold)["args_ok"]
    assert not grader.grade([("head_to_head", {"team1": "Man United", "team2": "Tottenham", "start_date": "2010-01-01", "league": "serie-a"})], gold)["args_ok"]


def test_grading_optional_and_any_of(grader):
    gold = [{"name": "record_vs_opponents", "args": {"team": "Arsenal", "sort_by": {"any_of": ["losses", "worst_points_per_game"]}, "limit": {"any_of": [5, None]}}}]
    assert grader.grade([("record_vs_opponents", {"team": "Arsenal", "sort_by": "losses"})], gold)["args_ok"]
    assert grader.grade([("record_vs_opponents", {"team": "Arsenal", "sort_by": "worst_points_per_game", "limit": 5})], gold)["args_ok"]
    assert not grader.grade([("record_vs_opponents", {"team": "Arsenal", "sort_by": "wins"})], gold)["args_ok"]
    assert grader.grade([], [])["args_ok"] and not grader.grade([("team_form", {"team": "Arsenal"})], [])["tool_ok"]


# --- SFT dataset -------------------------------------------------------------

def _trace(id_, question, answer="Answer.", source="app", **extra):
    return {
        "id": id_, "ts": "2026-01-01T00:00:00Z", "source": source, "question": question,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": question},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "team_form", "arguments": '{"team": "Arsenal"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "content": '{"result": {}}'},
            {"role": "assistant", "content": answer},
        ],
        "tool_calls": [{"name": "team_form", "arguments": {"team": "Arsenal"}, "error": None}],
        "answer": answer, **extra,
    }


def test_chat_messages_use_object_arguments():
    msgs = to_chat_messages(_trace("a", "q")["messages"])
    assert msgs[2] == {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "team_form", "arguments": {"team": "Arsenal"}}}]}
    assert msgs[3] == {"role": "tool", "name": "team_form", "content": '{"result": {}}'}


def test_build_records_filters_and_dedupes():
    tools = SkillRegistry.load().tool_schemas()
    traces = [
        _trace("liked", "Arsenal form?"),
        _trace("dup", "arsenal form"),  # same question, not liked: loses to "liked"
        _trace("disliked", "Chelsea form?"),
        _trace("distilled-bad", "Spurs form?", source="distill", verified=False),
        _trace("distilled-good", "Everton form?", source="distill", verified=True),
        _trace("failed", "Leeds form?", answer="I couldn't produce an answer."),
        _trace("heldout", "Who won La Liga in 2010?"),
    ]
    ratings = {"liked": 1, "disliked": -1}
    built = build_records(traces, ratings, tools, holdout_questions=["who won la liga in 2010"])
    assert sorted(r["id"] for r in built["records"]) == ["distilled-good", "liked"]
    assert built["dropped"] == {
        "duplicate question": 1, "disliked": 1, "distilled, calls did not match gold": 1,
        "no answer": 1, "question is in the eval set": 1,
    }
    liked_only = build_records(traces, ratings, tools, require_like=True)
    assert sorted(r["id"] for r in liked_only["records"]) == ["distilled-good", "liked"]


def test_alternative_gold_calls(db, grader):
    items = [i for i in generate(SkillContext(db_file=db), per_template=3, seed=2) if i["template"] == "goals_all_leagues"]
    item = items[0]
    season = item["gold"][0]["args"]["season"]
    per_league = [("league_stats", {"league": lg, "season": season}) for lg in ["premier-league", "la-liga", "serie-a", "bundesliga", "ligue-1"]]
    assert grader.grade_item([("league_stats", {"season": season})], item)["args_ok"]
    assert grader.grade_item(per_league, item)["args_ok"]
    assert not grader.grade_item(per_league[:2], item)["args_ok"]


# --- fine-tuning loss mask (needs transformers and a local tokenizer) ---------

def test_loss_mask_covers_only_the_models_turns(monkeypatch):
    import os

    pytest.importorskip("transformers")
    path = os.getenv("FOOTQA_TEST_TOKENIZER")  # e.g. a local Qwen3 checkout
    if not path:
        pytest.skip("set FOOTQA_TEST_TOKENIZER to a local model directory")
    from transformers import AutoTokenizer

    from training.finetune_lora import IGNORE, encode

    tok = AutoTokenizer.from_pretrained(path)
    trace = _trace("t", "Arsenal form?", answer="Arsenal are in good form.")
    trace["messages"][1:1] = [{"role": "user", "content": "earlier"}, {"role": "assistant", "content": "HISTORY"}]
    record = {"messages": to_chat_messages(trace["messages"]), "tools": SkillRegistry.load().tool_schemas()}
    ex = encode(tok, record, 50000)
    trained = tok.decode([i for i, lab in zip(ex["input_ids"], ex["labels"]) if lab != IGNORE])
    assert '"team_form"' in trained and "Arsenal are in good form." in trained
    assert "HISTORY" not in trained and "Arsenal form?" not in trained and '{"result"' not in trained


# --- OpenRouter ----------------------------------------------------------------

def test_openai_key_is_never_sent_to_other_servers(monkeypatch):
    from core.llm import load_api_key

    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    monkeypatch.delenv("FOOTQA_LLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert load_api_key(base_url="https://openrouter.ai/api/v1") is None
    assert load_api_key(base_url="http://localhost:8080/v1") is None
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or")
    assert load_api_key(base_url="https://openrouter.ai/api/v1") == "sk-or"
    assert load_api_key(base_url="http://localhost:8080/v1") is None
    monkeypatch.setenv("FOOTQA_LLM_API_KEY", "sk-llm")
    assert load_api_key(base_url="https://openrouter.ai/api/v1") == "sk-llm"
    import core.llm

    monkeypatch.setattr(core.llm, "BASE_URL", None)  # OpenAI
    assert load_api_key() == "sk-openai"


def test_cost_is_summed_when_reported(db):
    from types import SimpleNamespace

    def costed(content=None, calls=None, cost=None):
        r = reply(content, calls)
        r.usage = SimpleNamespace(prompt_tokens=100, completion_tokens=10, cost=cost)
        return r

    client = FakeClient(costed(calls=[tool_call(1, "team_form", {"team": "Arsenal"})], cost=0.0004), costed("Good.", cost=0.0001))
    out = FootballAgent(db_file=db, client=client).ask("Arsenal form?")
    assert out.usage == {"prompt_tokens": 200, "completion_tokens": 20, "model_calls": 2, "cost_usd": 0.0005}
    plain = FakeClient(costed(calls=[tool_call(1, "team_form", {"team": "Arsenal"})]), costed("Good."))
    assert "cost_usd" not in FootballAgent(db_file=db, client=plain).ask("Arsenal form?").usage


def test_extra_body_is_sent(db, monkeypatch):
    import core.agent

    monkeypatch.setattr(core.agent, "request_options", lambda *a, **k: {"extra_body": {"provider": {"require_parameters": True}}})
    client = FakeClient(reply("Hi."))
    FootballAgent(db_file=db, client=client).ask("hello")
    assert client.requests[0]["extra_body"] == {"provider": {"require_parameters": True}}


def test_default_is_openrouter_with_mistral(monkeypatch):
    from core import llm

    _no_keys(monkeypatch)
    # Nothing set: OpenRouter is the target (keyword mode until a key is set).
    assert llm._resolve_base_url() == llm.OPENROUTER_URL
    assert llm._default_model(llm.OPENROUTER_URL) == "mistralai/mistral-5-nano"
    # An OpenRouter key: OpenRouter, even if an OpenAI key is also set.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or")
    assert llm._resolve_base_url() == llm.OPENROUTER_URL
    # Only an OpenAI key: OpenAI with gpt-5-mini, as before the switch.
    monkeypatch.delenv("OPENROUTER_API_KEY")
    assert llm._resolve_base_url() is None and llm._default_model(None) == "gpt-5-mini"
    # An explicit server wins.
    monkeypatch.setenv("FOOTQA_LLM_BASE_URL", "http://localhost:8080/v1")
    assert llm._resolve_base_url() == "http://localhost:8080/v1"
    # FOOTQA_MODEL overrides; a bare OpenAI name works on OpenRouter.
    monkeypatch.setenv("FOOTQA_MODEL", "gpt-5-mini")
    assert llm._default_model(llm.OPENROUTER_URL) == "openai/gpt-5-mini"
    monkeypatch.setenv("FOOTQA_MODEL", "qwen/qwen3.7-flash")
    assert llm._default_model(llm.OPENROUTER_URL) == "qwen/qwen3.7-flash"


def test_openrouter_request_options(monkeypatch):
    from core import llm

    monkeypatch.setattr(llm, "EXTRA_BODY", None)
    body = llm.request_options(llm.OPENROUTER_URL)["extra_body"]
    assert body["models"] == ["qwen/qwen3.7-flash", "deepseek/deepseek-v4.1-flash-1214"]
    assert body["provider"] == {"require_parameters": True, "data_collection": "deny"}
    assert "models" not in llm.request_options(llm.OPENROUTER_URL, fallbacks=False)["extra_body"]
    assert llm.request_options("http://localhost:8080/v1") == {}
    # Changing the returned options never changes the defaults.
    body["models"].append("x")
    assert len(llm.OPENROUTER_OPTIONS["models"]) == 2
    # FOOTQA_LLM_EXTRA_BODY replaces the defaults; {} sends nothing.
    monkeypatch.setattr(llm, "EXTRA_BODY", {})
    assert llm.request_options(llm.OPENROUTER_URL) == {}


def test_agent_sends_openrouter_options(db, monkeypatch):
    from core import llm

    monkeypatch.setattr(llm, "EXTRA_BODY", None)
    client = FakeClient(reply("Hi."))
    client.base_url = "https://openrouter.ai/api/v1/"
    FootballAgent(db_file=db, client=client).ask("hello")
    assert client.requests[0]["extra_body"]["models"][0] == "qwen/qwen3.7-flash"
    client = FakeClient(reply("Hi."))
    client.base_url = "https://openrouter.ai/api/v1/"
    FootballAgent(db_file=db, client=client, fallbacks=False).ask("hello")
    assert "models" not in client.requests[0]["extra_body"]
