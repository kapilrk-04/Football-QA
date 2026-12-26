"""The question-answering agent.

With a model configured (core/llm.py), the model gets every skill in skills/ as a tool and runs a
tool-calling loop: it may call several skills (in parallel or one after
another), see errors and retry, then write the answer from the results.
Without a key, a keyword router picks one skill and the result is rendered as
markdown, so the app still works offline.
"""
import json
import logging
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .config import DB_PATH, FIXTURES_TABLE
from .db import get_unique_teams
from .llm import DEFAULT_MODEL, add_usage, make_client, request_options
from .query_analysis import extract_teams, infer_league_from_query
from .skills import MAX_RESULT_CHARS, SkillContext, SkillRegistry

log = logging.getLogger(__name__)

MAX_STEPS = 6

SYSTEM_PROMPT = """You are FootyApp, a football (soccer) statistics assistant for the top five \
European leagues: Premier League, La Liga, Serie A, Bundesliga and Ligue 1.

Today is {today} (UTC).
Data: {coverage}

Rules:
- Every number, result, date and name in your answer must come from a tool result \
in this conversation. Never answer from memory, even for famous facts.
- Prefer the specific skills; use sql_query only when none fits.
- If a tool returns an error, fix the arguments (e.g. use a suggested team name or \
list_teams) and try again rather than giving up.
- You may call several tools, at once or in sequence, to answer one question.
- State the period your numbers cover (e.g. "in 2022-2023" or "since 1993"). \
"This season" means {current_season}.
- If the data cannot answer the question (players, transfers, cup or European \
competitions, other leagues), say so plainly.
- Be concise. Use a markdown table for standings or lists of matches.
"""


@dataclass
class ToolCall:
    name: str
    arguments: Dict[str, Any]
    result: Dict[str, Any]


@dataclass
class AgentResult:
    answer: str
    tool_calls: List[ToolCall] = field(default_factory=list)
    mode: str = "llm"  # "llm" or "keyword"
    # Token counts summed over every model call for this question, plus
    # "cost_usd" when the server reports costs (OpenRouter does).
    usage: Dict[str, Any] = field(default_factory=lambda: {"prompt_tokens": 0, "completion_tokens": 0, "model_calls": 0})
    # The full conversation sent to the model, ending with the answer: what
    # gets logged as training data (see core/traces.py).
    messages: List[Dict[str, Any]] = field(default_factory=list)
    model: Optional[str] = None

    def trace(self) -> List[Dict[str, Any]]:
        return [asdict(c) for c in self.tool_calls]


class FootballAgent:
    def __init__(
        self,
        registry: Optional[SkillRegistry] = None,
        db_file: str = DB_PATH,
        client: Any = "auto",
        model: str = DEFAULT_MODEL,
        max_steps: int = MAX_STEPS,
        fallbacks: bool = True,
    ) -> None:
        self.registry = registry or SkillRegistry.load()
        self.db_file = db_file
        self.client = make_client() if client == "auto" else client
        self.model = model
        self.max_steps = max_steps
        # OpenRouter's fallback models (core/llm.py); off when comparing
        # models, so a failing model isn't silently replaced.
        self.fallbacks = fallbacks
        self.base_url = str(getattr(self.client, "base_url", "") or "") or None

    # -- public --------------------------------------------------------------

    def ask(self, question: str, history: Optional[Sequence[Dict[str, Any]]] = None) -> AgentResult:
        ctx = SkillContext(db_file=self.db_file)
        if self.client is None:
            return self._keyword_answer(question, ctx)
        try:
            return self._llm_answer(question, history or [], ctx)
        except Exception as exc:  # API down, bad key, rate limit...
            log.exception("LLM call failed; falling back to keyword routing")
            result = self._keyword_answer(question, ctx)
            result.answer = f"_(The language model is unavailable: {type(exc).__name__}. Showing a basic answer.)_\n\n{result.answer}"
            return result

    def system_prompt(self, ctx: SkillContext) -> str:
        return SYSTEM_PROMPT.format(
            today=ctx.now.strftime("%Y-%m-%d"),
            coverage=data_coverage(ctx),
            current_season=ctx.latest_season() or "the latest season in the data",
        )

    # -- LLM tool loop -------------------------------------------------------

    def _llm_answer(self, question: str, history: Sequence[Dict[str, Any]], ctx: SkillContext) -> AgentResult:
        messages: List[Dict[str, Any]] = [{"role": "system", "content": self.system_prompt(ctx)}]
        messages += _history_messages(history)
        messages.append({"role": "user", "content": question})
        tools = self.registry.tool_schemas()
        calls: List[ToolCall] = []
        guided = set()
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "model_calls": 0}

        def finish(answer: str) -> AgentResult:
            messages.append({"role": "assistant", "content": answer})
            return AgentResult(answer=answer, tool_calls=calls, usage=usage, messages=messages, model=self.model)

        for step in range(self.max_steps + 1):
            final_step = step == self.max_steps
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools,
                # On the last step, force a written answer from what we have.
                tool_choice="none" if final_step else "auto",
                **request_options(self.base_url, self.fallbacks),
            )
            add_usage(usage, resp)
            msg = resp.choices[0].message
            content = msg.content or ""
            requested = structured_tool_calls(msg)
            if not requested:
                # Small open models often write the call as text instead of
                # using the tool-call field (e.g. when the server's parser
                # is not configured); accept those too.
                requested, content = parse_text_tool_calls(content, self.registry.skills)
            if final_step or not requested:
                return finish(content.strip() or "I couldn't produce an answer.")

            messages.append(
                {
                    "role": "assistant",
                    "content": content or None,
                    "tool_calls": [
                        {"id": cid, "type": "function", "function": {"name": name, "arguments": args}}
                        for cid, name, args in requested
                    ],
                }
            )
            for cid, name, args in requested:
                result = self.registry.call(name, args, ctx)
                calls.append(ToolCall(name=name, arguments=_args_dict(args), result=result))
                payload: Dict[str, Any] = {"result": result}
                skill = self.registry.skills.get(name)
                if skill and skill.guidance and name not in guided:
                    payload["guidance"] = skill.guidance  # sent once per question
                    guided.add(name)
                messages.append({"role": "tool", "tool_call_id": cid, "content": _truncate_json(payload)})
        raise AssertionError("unreachable")

    # -- no-LLM fallback -----------------------------------------------------

    def _keyword_answer(self, question: str, ctx: SkillContext) -> AgentResult:
        def league_of(team: str) -> Optional[str]:
            rows = ctx.query(
                "SELECT league_name FROM matches WHERE HomeTeam = ? ORDER BY Date DESC LIMIT 1", (team,)
            )
            return rows[0]["league_name"] if rows else None

        name, args = route_keywords(question, get_unique_teams(self.db_file), league_of)
        result = self.registry.call(name, args, ctx)
        call = ToolCall(name=name, arguments=args, result=result)
        header = f"**{name.replace('_', ' ').title()}**" + (f" ({_describe_args(args)})" if args else "")
        return AgentResult(answer=header + "\n\n" + render_markdown(result), tool_calls=[call], mode="keyword")


# --- helpers -----------------------------------------------------------------

def data_coverage(ctx: SkillContext) -> str:
    rows = ctx.query("SELECT league_name, MIN(Date) AS first, MAX(Date) AS last, COUNT(*) AS n FROM matches GROUP BY league_name")
    parts = [f"{r['league_name']} results {r['first']} to {r['last']}" for r in rows]
    text = "; ".join(parts) + ". Shots, cards and corners from 2000-01 (Premier League, Bundesliga) or 2005-06 (others)."
    if ctx.table_exists(FIXTURES_TABLE):
        updated = ctx.query(f"SELECT MAX(updated_at) AS t FROM {FIXTURES_TABLE}")[0]["t"]
        if updated:
            text += f" Fixtures and results refreshed daily; last refresh {updated}."
    return text


def _history_messages(history: Sequence[Dict[str, Any]], keep: int = 10) -> List[Dict[str, Any]]:
    """Gradio chat history -> plain user/assistant text messages (last few turns)."""
    out = []
    for item in list(history)[-keep:]:
        role = item.get("role")
        content = item.get("content")
        if isinstance(content, list):  # content blocks
            content = " ".join(c.get("text", "") for c in content if isinstance(c, dict))
        if role in ("user", "assistant") and isinstance(content, str) and content.strip():
            out.append({"role": role, "content": content})
    return out


def structured_tool_calls(msg: Any) -> List[Tuple[str, str, str]]:
    out = []
    for tc in getattr(msg, "tool_calls", None) or []:
        args = tc.function.arguments
        out.append((tc.id, tc.function.name, args if isinstance(args, str) else json.dumps(args)))
    return out


_TOOL_CALL_TAG = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.S)


def parse_text_tool_calls(content: str, known: Dict[str, Any]) -> Tuple[List[Tuple[str, str, str]], str]:
    """Tool calls written into the message text, in the formats small models use:
    Hermes/Qwen `<tool_call>{...}</tool_call>`, Mistral `[TOOL_CALLS] [...]`,
    or a bare JSON object or list. Returns (calls, remaining text). Only
    names of real skills count, so ordinary JSON in an answer is left alone."""
    if not content or ("{" not in content):
        return [], content
    blobs = _TOOL_CALL_TAG.findall(content)
    rest = _TOOL_CALL_TAG.sub("", content) if blobs else ""
    if not blobs:
        stripped = content.strip()
        stripped = re.sub(r"^(\[TOOL_CALLS\]|<\|python_tag\|>)\s*", "", stripped)
        stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", stripped)
        if not stripped.startswith(("{", "[")):
            return [], content
        blobs = [stripped]
    calls = []
    for blob in blobs:
        try:
            data = json.loads(blob)
        except ValueError:
            return [], content
        for item in data if isinstance(data, list) else [data]:
            if not isinstance(item, dict):
                return [], content
            name = item.get("name") or (item.get("function") or {}).get("name")
            args = item.get("arguments", item.get("parameters", (item.get("function") or {}).get("arguments", {})))
            if name not in known:
                return [], content
            calls.append((f"text_call_{len(calls) + 1}", name, args if isinstance(args, str) else json.dumps(args)))
    return calls, rest.strip()


def _args_dict(args: Any) -> Dict[str, Any]:
    if isinstance(args, dict):
        return args
    try:
        parsed = json.loads(args or "{}")
        return parsed if isinstance(parsed, dict) else {"_raw": args}
    except (TypeError, ValueError):
        return {"_raw": args}


def _truncate_json(payload: Dict[str, Any], limit: int = MAX_RESULT_CHARS) -> str:
    text = json.dumps(payload, default=str)
    if len(text) <= limit:
        return text
    return text[:limit] + ' ... [truncated: ask for fewer rows or a narrower period]"'


def _describe_args(args: Dict[str, Any]) -> str:
    return ", ".join(f"{k}: {v}" for k, v in args.items())


# --- keyword routing (used without an LLM) -----------------------------------

_SEASON = re.compile(r"\b((?:19|20)\d{2})\s*[-/]\s*((?:19|20)?\d{2})\b")
_YEAR = re.compile(r"\b((?:19|20)\d{2})\b")

ROUTES: List[Tuple[str, re.Pattern]] = [
    ("upcoming_fixtures", re.compile(r"\b(next|upcoming|fixtures?|schedule[ds]?|when (do|does|is|are|will))\b")),
    ("league_table", re.compile(r"\b(table|standings|won the league|champions|relegated|top of)\b")),
    ("referee_stats", re.compile(r"\breferees?\b")),
    ("match_search", re.compile(r"\b(biggest|highest[- ]scoring|largest|heaviest|thrash|last time)\b")),
    ("team_stats", re.compile(r"\b(shots?|corners?|cards?|fouls?|stats|statistics)\b")),
    ("head_to_head", re.compile(r"\b(vs\.?|v|versus|against|head[- ]to[- ]head|h2h)\b")),
    ("team_form", re.compile(r"\b(form|recent|lately|last \d+)\b")),
]


def route_keywords(
    question: str, teams: Sequence[str], league_of: Optional[Callable[[str], Optional[str]]] = None
) -> Tuple[str, Dict[str, Any]]:
    q = question.lower()
    found = extract_teams(question, teams)
    league = infer_league_from_query(question)
    season = None
    m = _SEASON.search(question)
    if m:
        season = f"{m.group(1)}-{int(m.group(1)) + 1}"
    elif _YEAR.search(question):
        year = int(_YEAR.search(question).group(1))
        season = f"{year - 1}-{year}"  # "the 2004 table" = the season that ended in 2004

    name = next((n for n, pattern in ROUTES if pattern.search(q)), None)
    if name == "head_to_head" and len(found) < 2:
        name = None
    if name is None:
        name = "team_record" if found else "league_stats"

    args: Dict[str, Any] = {}
    if name == "head_to_head":
        args = {"team1": found[0], "team2": found[1]}
    elif name == "upcoming_fixtures":
        args = {"team": found[0]} if found else {}
        if len(found) > 1:
            args["opponent"] = found[1]
    elif name == "league_table":
        team_league = league_of(found[0]) if (found and league_of) else None
        args = {"league": league or team_league or "premier-league"}
    elif name == "match_search":
        args = {"sort": "biggest_margin" if "biggest" in q or "largest" in q or "heaviest" in q else
                "most_goals" if "scoring" in q else "recent", "limit": 5}
        if found:
            args["team"] = found[0]
            if "win" in q or "beat" in q or "biggest" in q:
                args["team_result"] = "win"
        if len(found) > 1:
            args["opponent"] = found[1]
    elif name in ("team_stats", "team_form", "team_record"):
        if not found:
            name, args = "league_stats", {}
        else:
            args = {"team": found[0]}
    if name in ("league_stats", "referee_stats") and league:
        args["league"] = league
    if season and name in ("head_to_head", "league_table", "team_stats", "team_record", "match_search", "league_stats", "referee_stats"):
        args["season"] = season
    return name, args


# --- markdown rendering of raw results (keyword mode) -------------------------

def render_markdown(result: Any, depth: int = 0) -> str:
    if isinstance(result, dict) and "error" in result and len(result) == 1:
        return f"⚠️ {result['error']}"
    if isinstance(result, dict):
        lines, blocks = [], []
        for key, value in result.items():
            label = key.replace("_", " ")
            if isinstance(value, list) and value and isinstance(value[0], dict):
                blocks.append(f"**{label}**\n\n" + _table(value))
            elif isinstance(value, dict):
                blocks.append(f"**{label}**\n\n" + render_markdown(value, depth + 1))
            elif isinstance(value, list):
                lines.append(f"- **{label}**: {', '.join(map(str, value)) or '—'}")
            else:
                lines.append(f"- **{label}**: {value if value is not None else '—'}")
        return "\n".join(lines) + ("\n\n" if lines and blocks else "") + "\n\n".join(blocks)
    if isinstance(result, list) and result and isinstance(result[0], dict):
        return _table(result)
    return str(result)


def _table(rows: List[Dict[str, Any]], limit: int = 25) -> str:
    cols: List[str] = []
    for r in rows[:limit]:
        for k, v in r.items():
            if k not in cols and not isinstance(v, (dict, list)):
                cols.append(k)
    head = "| " + " | ".join(c.replace("_", " ") for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    body = ["| " + " | ".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + " |" for r in rows[:limit]]
    more = [f"\n_{len(rows) - limit} more rows not shown_"] if len(rows) > limit else []
    return "\n".join([head, sep] + body + more)
