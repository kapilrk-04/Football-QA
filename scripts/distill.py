"""Have a strong "teacher" model answer synthetic questions, and keep the good runs.

Each question from scripts/generate_questions.py goes through the full agent
(real tool calls, real results, written answer). A run is marked verified
when the teacher's first tool calls match the gold calls (training/grading.py)
and it ends in an answer. Runs are written as traces, so build_sft_dataset.py
reads them next to traces from the live app.

    python scripts/generate_questions.py --per-template 150 --seed 7 --out data/synth/distill.jsonl
    python scripts/distill.py --questions data/synth/distill.jsonl --out data/traces --workers 4

    # teacher on another OpenAI-compatible server (a large open model, say)
    python scripts/distill.py --questions ... --base-url https://api.example.com/v1 --model big-model

Only train-split questions are used unless --split says otherwise, so the
eval's test phrasings stay unseen. Questions already distilled into --out are
skipped, so an interrupted run can be restarted.

Check the provider's terms before training on its outputs: some forbid
using them to build competing models.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.agent import FootballAgent  # noqa: E402
from core.config import DB_PATH  # noqa: E402
from core.llm import DEFAULT_MODEL, describe_backend, make_client  # noqa: E402
from core.skills import SkillContext  # noqa: E402
from core.traces import TraceLogger, iter_traces  # noqa: E402
from training.grading import Grader  # noqa: E402


def first_calls(messages):
    for m in messages:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            out = []
            for tc in m["tool_calls"]:
                try:
                    args = json.loads(tc["function"]["arguments"] or "{}")
                except (TypeError, ValueError):
                    args = {}
                out.append((tc["function"]["name"], args if isinstance(args, dict) else {}))
            return out
    return []


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", required=True)
    parser.add_argument("--out", default="data/traces", help="trace directory (default %(default)s)")
    parser.add_argument("--split", default="train", choices=["train", "test", "all"])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--db", default=DB_PATH)
    args = parser.parse_args(argv)

    client = make_client(base_url=args.base_url)
    if client is None:
        print("No model configured: set OPENAI_API_KEY, or pass --base-url.", file=sys.stderr)
        return 2
    with open(args.questions, encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    items = [i for i in items if args.split == "all" or i["split"] == args.split]
    done = {t.get("synth_id") for t in iter_traces(args.out) if t.get("source") == "distill"}
    items = [i for i in items if i["id"] not in done][: args.limit]
    print(f"{len(items)} questions to distill with {describe_backend(args.model, args.base_url)} ({len(done)} already done)")

    tracer = TraceLogger(args.out)
    agent = FootballAgent(db_file=args.db, client=client, model=args.model, fallbacks=False)
    grader = Grader(SkillContext(db_file=args.db))
    backend = describe_backend(args.model, args.base_url)

    def run(item):
        t0 = time.monotonic()
        result = agent.ask(item["question"])
        grade = grader.grade_item(first_calls(result.messages), item) if result.mode == "llm" else {"args_ok": False}
        tracer.log(
            item["question"], result, latency_s=time.monotonic() - t0, source="distill", backend=backend,
            extra={"synth_id": item["id"], "template": item["template"], "gold": item["gold"], "verified": grade["args_ok"]},
        )
        return item, result, grade

    kept = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(run, item) for item in items]
        for n, fut in enumerate(as_completed(futures), 1):
            try:
                item, result, grade = fut.result()
            except Exception as exc:
                print(f"[{n}/{len(items)}] error: {type(exc).__name__}: {exc}")
                continue
            kept += grade["args_ok"]
            mode = "" if result.mode == "llm" else " (keyword fallback: model failed)"
            print(f"[{n}/{len(items)}] {'kept' if grade['args_ok'] else 'drop'} {item['question'][:70]}{mode}", flush=True)
    print(f"\nverified {kept}/{len(items)}; traces in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
