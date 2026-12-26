"""Smoke test: send real questions through the full agent and check the answers.

Unlike the unit tests, this uses a real model (the configured one, by default
mistral-5-nano on OpenRouter; any OpenAI-compatible server with --base-url), so it checks
that the model picks sensible skills, recovers from errors, and answers from
the data rather than from memory. Each run costs a little API credit
(roughly 10-20k tokens per case).

    python scripts/smoke_test.py                    # all cases
    python scripts/smoke_test.py --only biggest_win follow_up -v
    python scripts/smoke_test.py --repeat 3         # flakiness check
    python scripts/smoke_test.py --model openai/gpt-5-mini --json report.json

    # on the server
    docker compose exec app python scripts/smoke_test.py

Exit code: 0 if every case passed, 1 if any failed, 2 if it could not run.
"""
import argparse
import json
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from core.agent import FootballAgent  # noqa: E402
from core.config import DB_PATH  # noqa: E402
from core.db import has_fixture_data  # noqa: E402
from core.llm import DEFAULT_MODEL, make_client  # noqa: E402

CASES_FILE = Path(__file__).resolve().parent / "smoke_cases.yaml"


@dataclass
class CaseResult:
    id: str
    status: str  # PASS, FAIL, SKIP
    reasons: List[str] = field(default_factory=list)
    answer: str = ""
    skills: List[str] = field(default_factory=list)
    tool_errors: int = 0
    seconds: float = 0.0
    tokens: int = 0
    cost_usd: Optional[float] = None


def load_cases(path: Path = CASES_FILE) -> List[Dict[str, Any]]:
    cases = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    ids = [c.get("id") for c in cases]
    if len(ids) != len(set(ids)) or not all(ids):
        raise ValueError(f"{path}: every case needs a unique id")
    for c in cases:
        if bool(c.get("question")) == bool(c.get("turns")):
            raise ValueError(f"{path}: case {c['id']} needs exactly one of question or turns")
    return cases


def evaluate(case: Dict[str, Any], answer: str, skills: Sequence[str]) -> List[str]:
    """Reasons the case failed; empty if it passed."""
    reasons = []
    # Models write scores with any dash ("9–0") and wrap them in markdown.
    answer = re.sub(r"[\u2010-\u2015\u2212]", "-", answer).replace("**", "")
    low = answer.lower()
    wanted = case.get("skills_any")
    if wanted and not set(wanted) & set(skills):
        reasons.append(f"expected a call to one of {wanted}, got {list(skills) or 'no skill calls'}")
    for text in case.get("answer_contains", []):
        if str(text).lower() not in low:
            reasons.append(f"answer is missing {text!r}")
    for pattern in case.get("answer_matches", []):
        if not re.search(pattern, answer, flags=re.I):
            reasons.append(f"answer does not match /{pattern}/")
    for text in case.get("answer_not_contains", []):
        if str(text).lower() in low:
            reasons.append(f"answer contains {text!r}, which the data cannot support")
    return reasons


def run_case(agent: FootballAgent, case: Dict[str, Any], fixtures_loaded: bool) -> CaseResult:
    if case.get("needs_fixtures") and not fixtures_loaded:
        return CaseResult(case["id"], "SKIP", ["no fixtures loaded (the ingestion pipeline has not run)"])
    turns = case.get("turns") or [case["question"]]
    history: List[Dict[str, str]] = []
    skills: List[str] = []
    errors = tokens = 0
    cost: Optional[float] = None
    answer = ""
    started = time.monotonic()
    for turn in turns:
        result = agent.ask(turn, history)
        if result.mode != "llm":
            # The agent fell back to keyword routing: the model call failed.
            return CaseResult(case["id"], "FAIL", ["the model call failed; see the answer"], result.answer)
        answer = result.answer
        skills += [c.name for c in result.tool_calls]
        errors += sum("error" in c.result for c in result.tool_calls)
        tokens += result.usage["prompt_tokens"] + result.usage["completion_tokens"]
        if "cost_usd" in result.usage:
            cost = (cost or 0.0) + result.usage["cost_usd"]
        history += [{"role": "user", "content": turn}, {"role": "assistant", "content": answer}]
    reasons = evaluate(case, answer, skills)
    return CaseResult(
        id=case["id"],
        status="FAIL" if reasons else "PASS",
        reasons=reasons,
        answer=answer,
        skills=skills,
        tool_errors=errors,
        seconds=round(time.monotonic() - started, 1),
        tokens=tokens,
        cost_usd=round(cost, 6) if cost is not None else None,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", metavar="ID", help="run only these case ids")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="model name (default: %(default)s)")
    parser.add_argument("--base-url", help="OpenAI-compatible server (default: as configured, normally OpenRouter)")
    parser.add_argument("--db", default=DB_PATH, help="SQLite file (default: %(default)s)")
    parser.add_argument("--cases", type=Path, default=CASES_FILE)
    parser.add_argument("--repeat", type=int, default=1, help="run each case N times")
    parser.add_argument("--json", type=Path, help="also write a JSON report here")
    parser.add_argument("-v", "--verbose", action="store_true", help="print every answer")
    args = parser.parse_args(argv)

    cases = load_cases(args.cases)
    if args.only:
        unknown = set(args.only) - {c["id"] for c in cases}
        if unknown:
            print(f"unknown case ids: {sorted(unknown)}", file=sys.stderr)
            return 2
        cases = [c for c in cases if c["id"] in args.only]
    client = make_client(base_url=args.base_url)
    if client is None:
        print("No model configured: set OPENROUTER_API_KEY (or another server's key, see core/llm.py). Nothing was run.", file=sys.stderr)
        return 2
    # Testing a specific model: no fallbacks, so its own failures show.
    agent = FootballAgent(db_file=args.db, client=client, model=args.model, fallbacks=args.model == DEFAULT_MODEL)
    fixtures_loaded = has_fixture_data(args.db)

    print(f"Smoke test: {len(cases)} cases x {args.repeat}, model {args.model}, db {args.db}\n")
    results: List[CaseResult] = []
    for case in cases:
        for _ in range(args.repeat):
            r = run_case(agent, case, fixtures_loaded)
            results.append(r)
            price = f" ${r.cost_usd:.4f}" if r.cost_usd is not None else ""
            detail = f"{r.seconds:5.1f}s {r.tokens:6d} tok{price}  skills: {', '.join(r.skills) or '-'}"
            if r.tool_errors and r.status == "PASS":
                detail += f"  ({r.tool_errors} tool error(s), recovered)"
            print(f"{r.status:4}  {r.id:24} {detail if r.status != 'SKIP' else r.reasons[0]}")
            for reason in r.reasons if r.status == "FAIL" else []:
                print(f"        - {reason}")
            if r.status == "FAIL" or (args.verbose and r.answer):
                print("        answer: " + r.answer.replace("\n", "\n                "))

    counts = {s: sum(r.status == s for r in results) for s in ("PASS", "FAIL", "SKIP")}
    tokens = sum(r.tokens for r in results)
    seconds = sum(r.seconds for r in results)
    costs = [r.cost_usd for r in results if r.cost_usd is not None]
    price = f" · ${sum(costs):.4f}" if costs else ""
    print(f"\n{counts['PASS']} passed, {counts['FAIL']} failed, {counts['SKIP']} skipped"
          f" · {tokens:,} tokens · {seconds:.0f}s{price}")
    if args.json:
        args.json.write_text(json.dumps(
            {"model": args.model, "summary": counts, "tokens": tokens, "cost_usd": sum(costs) if costs else None, "results": [asdict(r) for r in results]},
            indent=2,
        ))
    return 1 if counts["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
