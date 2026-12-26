"""Tool-selection eval: does a model pick the right skills with the right arguments?

Sends each synthetic question (training/synth.py) with the real system prompt
and skill schemas, takes the model's first reply only, and grades the calls
against the gold ones (training/grading.py). That is the decision a small
model most often gets wrong, and it is cheap: one model call per question,
no tool execution. Use it to compare models before switching the app, and to
check a fine-tuned model against its base.

    # current model (OpenAI)
    python scripts/eval_routing.py

    # any OpenAI-compatible server: vLLM, Ollama, llama.cpp...
    python scripts/eval_routing.py --base-url http://localhost:8080/v1 --model qwen3-4b

    python scripts/eval_routing.py --split all --limit 50 --json eval.json -v

    # re-score a saved run after changing the grader (no model calls)
    python scripts/eval_routing.py --regrade eval.json

Answer quality is a separate question: run scripts/smoke_test.py for that.
Exit code: 0 on success, 2 if it could not run.
"""
import argparse
import collections
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.agent import FootballAgent, parse_text_tool_calls, structured_tool_calls  # noqa: E402
from core.config import DB_PATH  # noqa: E402
from core.llm import DEFAULT_MODEL, describe_backend, make_client  # noqa: E402
from core.skills import SkillContext  # noqa: E402
from training.grading import Grader  # noqa: E402
from training.synth import generate  # noqa: E402


def load_questions(path: str, split: str, db: str, per_template: int) -> List[Dict[str, Any]]:
    if path:
        with open(path, encoding="utf-8") as f:
            items = [json.loads(line) for line in f if line.strip()]
    else:
        items = generate(SkillContext(db_file=db), per_template=per_template, seed=1234)
    return [i for i in items if split == "all" or i["split"] == split]


def first_step(agent: FootballAgent, question: str, ctx: SkillContext, max_tokens: int):
    """The model's first reply: (calls as [(name, args dict)], text, usage)."""
    messages = [{"role": "system", "content": agent.system_prompt(ctx)}, {"role": "user", "content": question}]
    resp = agent.client.chat.completions.create(
        model=agent.model,
        messages=messages,
        tools=agent.registry.tool_schemas(),
        tool_choice="auto",
        temperature=0,
        max_tokens=max_tokens,
    )
    msg = resp.choices[0].message
    raw = structured_tool_calls(msg)
    text = msg.content or ""
    if not raw:
        raw, text = parse_text_tool_calls(text, agent.registry.skills)
    calls = []
    for _, name, args in raw:
        try:
            parsed = json.loads(args or "{}")
        except ValueError:
            parsed = {"_unparseable": args}
        calls.append((name, parsed if isinstance(parsed, dict) else {"_unparseable": args}))
    usage = getattr(resp, "usage", None)
    return calls, text, (getattr(usage, "prompt_tokens", 0) or 0, getattr(usage, "completion_tokens", 0) or 0)


def report(results: List[Dict[str, Any]]) -> collections.Counter:
    by_template: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for r in results:
        c = by_template[r["template"]]
        c["n"] += 1
        c["tool"] += r["tool_ok"]
        c["args"] += r["args_ok"]
    total = collections.Counter()
    print(f"\n{'template':<22}{'n':>4}{'tool':>8}{'args':>8}")
    for name in sorted(by_template):
        c = by_template[name]
        total.update(c)
        print(f"{name:<22}{c['n']:>4}{c['tool'] / c['n']:>8.0%}{c['args'] / c['n']:>8.0%}")
    if total["n"]:
        print(f"{'ALL':<22}{total['n']:>4}{total['tool'] / total['n']:>8.0%}{total['args'] / total['n']:>8.0%}")
    return total


def regrade(path: str, db: str, verbose: bool) -> int:
    data = json.loads(Path(path).read_text())
    grader = Grader(SkillContext(db_file=db))
    for r in data["results"]:
        r.update(grader.grade([(p["name"], p["args"]) for p in r["predicted"]], r["gold"]))
        if verbose and not r["args_ok"]:
            print(f"miss: {r['question']}\n  gold: {json.dumps(r['gold'])}\n  got:  {json.dumps(r['predicted'])}")
    total = report(data["results"])
    data["summary"].update(tool_accuracy=total["tool"] / max(total["n"], 1), args_accuracy=total["args"] / max(total["n"], 1))
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", help="JSONL from generate_questions.py (default: generate a fresh set)")
    parser.add_argument("--split", default="test", choices=["train", "test", "all"])
    parser.add_argument("--per-template", type=int, default=9, help="when generating (default %(default)s)")
    parser.add_argument("--limit", type=int, help="stop after this many questions")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", help="OpenAI-compatible server (default: FOOTQA_LLM_BASE_URL or OpenAI)")
    parser.add_argument("--max-tokens", type=int, default=400)
    parser.add_argument("--db", default=DB_PATH)
    parser.add_argument("--json", help="write per-question results here")
    parser.add_argument("-v", "--verbose", action="store_true", help="print every miss")
    parser.add_argument("--regrade", metavar="JSON", help="re-score the predictions saved in an earlier --json file")
    args = parser.parse_args(argv)
    if args.regrade:
        return regrade(args.regrade, args.db, args.verbose)

    client = make_client(base_url=args.base_url)
    if client is None:
        print("No model configured: set OPENAI_API_KEY, or pass --base-url.", file=sys.stderr)
        return 2
    items = load_questions(args.questions, args.split, args.db, args.per_template)[: args.limit]
    ctx = SkillContext(db_file=args.db)
    agent = FootballAgent(db_file=args.db, client=client, model=args.model)
    grader = Grader(ctx)
    print(f"{len(items)} questions, {describe_backend(args.model, args.base_url)}\n")

    results = []
    tokens = [0, 0]
    started = time.monotonic()
    for n, item in enumerate(items, 1):
        t0 = time.monotonic()
        try:
            calls, text, usage = first_step(agent, item["question"], ctx, args.max_tokens)
            error = None
        except Exception as exc:  # keep going; count it as a miss
            calls, text, usage, error = [], "", (0, 0), f"{type(exc).__name__}: {exc}"
        grade = grader.grade(calls, item["gold"])
        tokens[0] += usage[0]
        tokens[1] += usage[1]
        rec = {**item, "predicted": [{"name": a, "args": b} for a, b in calls], "text": text[:500], "error": error,
               "latency_s": round(time.monotonic() - t0, 2), **grade}
        results.append(rec)
        mark = "ok " if grade["args_ok"] else ("arg" if grade["tool_ok"] else "XX ")
        print(f"[{n:>3}/{len(items)}] {mark} {item['question'][:70]}", flush=True)
        if args.verbose and not grade["args_ok"]:
            print(f"        gold: {json.dumps(item['gold'])}\n        got:  {json.dumps(rec['predicted'])}" + (f"\n        error: {error}" if error else ""))

    total = report(results)
    elapsed = time.monotonic() - started
    if total["n"]:
        print(f"\n{elapsed:.0f}s ({elapsed / total['n']:.1f}s per question), tokens: {tokens[0]} prompt, {tokens[1]} completion")
    if args.json:
        summary = {"model": args.model, "base_url": args.base_url, "n": total["n"],
                   "tool_accuracy": total["tool"] / max(total["n"], 1), "args_accuracy": total["args"] / max(total["n"], 1),
                   "seconds": round(elapsed, 1), "tokens": {"prompt": tokens[0], "completion": tokens[1]}}
        Path(args.json).write_text(json.dumps({"summary": summary, "results": results}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
