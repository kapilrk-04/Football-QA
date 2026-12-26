"""Build the fine-tuning set from trace directories (see training/sft.py).

    python scripts/build_sft_dataset.py --traces data/traces /data/traces --out data/sft

    # only answers users liked (plus verified distilled runs)
    python scripts/build_sft_dataset.py --traces /data/traces --require-like

Writes train.jsonl and val.jsonl (records with "messages" and "tools") and
prints how many traces were dropped and why. Questions from the routing
eval's test split are always left out, so eval scores stay honest.
"""
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.config import DB_PATH  # noqa: E402
from core.skills import SkillContext, SkillRegistry  # noqa: E402
from core.traces import iter_traces, load_feedback  # noqa: E402
from training.sft import build_records  # noqa: E402
from training.synth import generate  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--traces", nargs="+", default=["data/traces"], help="trace directories")
    parser.add_argument("--out", default="data/sft")
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--require-like", action="store_true", help="app traces only when the user liked the answer")
    parser.add_argument("--holdout", help="questions JSONL whose test split is excluded (default: the eval's generated set)")
    parser.add_argument("--db", default=DB_PATH)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    traces, ratings = [], {}
    for directory in args.traces:
        if not Path(directory).is_dir():
            print(f"skipping {directory}: not a directory", file=sys.stderr)
            continue
        traces.extend(iter_traces(directory))
        ratings.update(load_feedback(directory))

    if args.holdout:
        with open(args.holdout, encoding="utf-8") as f:
            holdout_items = [json.loads(line) for line in f if line.strip()]
    else:  # the same set scripts/eval_routing.py generates by default
        holdout_items = generate(SkillContext(db_file=args.db), per_template=9, seed=1234)
    holdout = [i["question"] for i in holdout_items if i["split"] == "test"]

    tools = SkillRegistry.load().tool_schemas()
    built = build_records(traces, ratings, tools, holdout, require_like=args.require_like)
    records = built["records"]
    random.Random(args.seed).shuffle(records)
    n_val = int(len(records) * args.val_fraction) if len(records) >= 20 else 0
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, chunk in (("val.jsonl", records[:n_val]), ("train.jsonl", records[n_val:])):
        with (out / name).open("w", encoding="utf-8") as f:
            for rec in chunk:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"{len(traces)} traces read; {len(records)} kept ({len(records) - n_val} train, {n_val} val) -> {out}")
    for reason, count in sorted(built["dropped"].items(), key=lambda kv: -kv[1]):
        print(f"  dropped {count:>5}  {reason}")
    return 0 if records else 1


if __name__ == "__main__":
    sys.exit(main())
