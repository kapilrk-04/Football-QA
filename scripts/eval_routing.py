"""Tool-selection eval: does a model pick the right skills with the right arguments?

Sends each synthetic question (training/synth.py) with the real system prompt
and skill schemas, takes the model's first reply only, and grades the calls
against the gold ones (training/grading.py). That is the decision a small
model most often gets wrong, and it is cheap: one model call per question,
no tool execution. Use it to compare models before switching the app, and to
check a fine-tuned model against its base.

    # the configured model (default: mistral-5-nano on OpenRouter)
    python scripts/eval_routing.py

    # any OpenAI-compatible server: vLLM, Ollama, llama.cpp...
    python scripts/eval_routing.py --base-url http://localhost:8080/v1 --model qwen3-4b

    # compare several OpenRouter models (OPENROUTER_API_KEY), with costs
    python scripts/eval_routing.py --base-url https://openrouter.ai/api/v1 --workers 8 -q \\
        --model openai/gpt-5-mini deepseek/deepseek-v4.1-flash-1214 qwen/qwen3.7-flash

    python scripts/eval_routing.py --split all --limit 50 --json eval.json -v

    # re-score a saved run after changing the grader (no model calls)
    python scripts/eval_routing.py --regrade eval.json

Answer quality is a separate question: run scripts/smoke_test.py for that.
Exit code: 0 on success, 2 if it could not run.
"""
import argparse
import collections
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.agent import FootballAgent, parse_text_tool_calls, structured_tool_calls  # noqa: E402
from core.config import DB_PATH  # noqa: E402
from core.llm import DEFAULT_MODEL, add_usage, describe_backend, make_client, request_options  # noqa: E402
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


def first_step(agent: FootballAgent, question: str, ctx: SkillContext, max_tokens: int, temperature: Optional[float] = 0):
    """The model's first reply: (calls as [(name, args dict)], text, usage dict)."""
    messages = [{"role": "system", "content": agent.system_prompt(ctx)}, {"role": "user", "content": question}]
    extra = {} if temperature is None else {"temperature": temperature}
    resp = agent.client.chat.completions.create(
        model=agent.model,
        messages=messages,
        tools=agent.registry.tool_schemas(),
        tool_choice="auto",
        max_tokens=max_tokens,
        **extra,
        **request_options(str(agent.client.base_url), fallbacks=False),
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
    usage: Dict[str, Any] = {}
    add_usage(usage, resp)
    return calls, text, usage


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
        r.update(grader.grade_item([(p["name"], p["args"]) for p in r["predicted"]], r))
        if verbose and not r["args_ok"]:
            print(f"miss: {r['question']}\n  gold: {json.dumps(r['gold'])}\n  got:  {json.dumps(r['predicted'])}")
    total = report(data["results"])
    data["summary"].update(tool_accuracy=total["tool"] / max(total["n"], 1), args_accuracy=total["args"] / max(total["n"], 1))
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False))
    return 0


def run_model(model: str, items: List[Dict[str, Any]], client: Any, args) -> Dict[str, Any]:
    ctx = SkillContext(db_file=args.db)
    agent = FootballAgent(db_file=args.db, client=client, model=model)
    grader = Grader(ctx)
    print(f"\n=== {describe_backend(model, args.base_url)}: {len(items)} questions", flush=True)

    def one(item):
        t0 = time.monotonic()
        try:
            calls, text, usage = first_step(agent, item["question"], ctx, args.max_tokens, args.temperature)
            error = None
        except Exception as exc:  # keep going; count it as a miss
            calls, text, usage, error = [], "", {}, f"{type(exc).__name__}: {exc}"
        return {**item, "predicted": [{"name": a, "args": b} for a, b in calls], "text": text[:500], "error": error,
                "usage": usage, "latency_s": round(time.monotonic() - t0, 2), **grader.grade_item(calls, item)}

    started = time.monotonic()
    results: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for n, rec in enumerate(pool.map(one, items), 1):
            results.append(rec)
            mark = "ok " if rec["args_ok"] else ("arg" if rec["tool_ok"] else "XX ")
            if args.verbose or not args.quiet:
                print(f"[{n:>3}/{len(items)}] {mark} {rec['question'][:70]}", flush=True)
            if args.verbose and not rec["args_ok"]:
                print(f"        gold: {json.dumps(rec['gold'])}\n        got:  {json.dumps(rec['predicted'])}"
                      + (f"\n        error: {rec['error']}" if rec["error"] else ""))
    elapsed = time.monotonic() - started
    total = report(results)
    n = max(total["n"], 1)
    costs = [r["usage"].get("cost_usd") for r in results if r["usage"].get("cost_usd") is not None]
    latencies = sorted(r["latency_s"] for r in results if not r["error"])
    summary = {
        "model": model, "base_url": args.base_url, "n": total["n"],
        "tool_accuracy": total["tool"] / n, "args_accuracy": total["args"] / n,
        "errors": sum(1 for r in results if r["error"]),
        "seconds": round(elapsed, 1),
        "median_latency_s": latencies[len(latencies) // 2] if latencies else None,
        "tokens": {"prompt": sum(r["usage"].get("prompt_tokens", 0) for r in results),
                   "completion": sum(r["usage"].get("completion_tokens", 0) for r in results)},
        "cost_usd": round(sum(costs), 6) if costs else None,
    }
    cost = f", ${summary['cost_usd'] / n * 1000:.3f} per 1000 questions" if costs else ""
    print(f"{elapsed:.0f}s, median {summary['median_latency_s']}s per question, {summary['errors']} errors{cost}")
    return {"summary": summary, "results": results}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", help="JSONL from generate_questions.py (default: generate a fresh set)")
    parser.add_argument("--split", default="test", choices=["train", "test", "all"])
    parser.add_argument("--per-template", type=int, default=9, help="when generating (default %(default)s)")
    parser.add_argument("--limit", type=int, help="stop after this many questions")
    parser.add_argument("--model", nargs="+", default=[DEFAULT_MODEL], help="one or more models to compare")
    parser.add_argument("--base-url", help="OpenAI-compatible server (default: as configured, normally OpenRouter)")
    parser.add_argument("--max-tokens", type=int, default=2000, help="room for reasoning models to think (default %(default)s)")
    parser.add_argument("--temperature", type=lambda v: None if v == "none" else float(v), default=0.0,
                        help="default 0; 'none' to not send it (some reasoning models refuse it)")
    parser.add_argument("--workers", type=int, default=1, help="parallel requests (hosted APIs: 8 is fine)")
    parser.add_argument("--db", default=DB_PATH)
    parser.add_argument("--json", help="write per-question results here (one file per model when comparing)")
    parser.add_argument("-q", "--quiet", action="store_true", help="only print the summaries")
    parser.add_argument("-v", "--verbose", action="store_true", help="print every miss")
    parser.add_argument("--regrade", metavar="JSON", help="re-score the predictions saved in an earlier --json file")
    args = parser.parse_args(argv)
    if args.regrade:
        return regrade(args.regrade, args.db, args.verbose)

    client = make_client(base_url=args.base_url)
    if client is None:
        print("No model configured: set OPENROUTER_API_KEY (or another server's key, see core/llm.py).", file=sys.stderr)
        return 2
    items = load_questions(args.questions, args.split, args.db, args.per_template)[: args.limit]

    runs = []
    for model in args.model:
        run = run_model(model, items, client, args)
        runs.append(run)
        if args.json:
            path = Path(args.json)
            if len(args.model) > 1:
                path = path.with_name(f"{path.stem}-{re.sub(r'[^A-Za-z0-9.-]+', '_', model)}{path.suffix}")
            path.write_text(json.dumps(run, indent=2, ensure_ascii=False))

    if len(runs) > 1:
        print(f"\n{'model':<44}{'tools':>7}{'args':>7}{'errors':>8}{'median s':>10}{'$/1000 q':>10}")
        for run in sorted(runs, key=lambda r: -r["summary"]["args_accuracy"]):
            s = run["summary"]
            per_k = f"{s['cost_usd'] / max(s['n'], 1) * 1000:.3f}" if s["cost_usd"] is not None else "-"
            print(f"{s['model'][:43]:<44}{s['tool_accuracy']:>7.0%}{s['args_accuracy']:>7.0%}{s['errors']:>8}"
                  f"{s['median_latency_s'] or 0:>10.1f}{per_k:>10}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
