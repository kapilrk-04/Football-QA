"""Write synthetic questions with gold skill calls (see training/synth.py).

    python scripts/generate_questions.py                       # data/synth/questions.jsonl
    python scripts/generate_questions.py --per-template 200 --seed 1 --out data/synth/big.jsonl

Use a small set (the default) for evals and a large one as distillation
prompts. Different seeds give different teams and seasons.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.config import DB_PATH  # noqa: E402
from core.skills import SkillContext  # noqa: E402
from training.synth import generate  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-template", type=int, default=12)
    parser.add_argument("--no-tool", type=int, default=30, help="out-of-scope questions that need no tool")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--db", default=DB_PATH)
    parser.add_argument("--out", default="data/synth/questions.jsonl")
    args = parser.parse_args(argv)

    items = generate(SkillContext(db_file=args.db), per_template=args.per_template, seed=args.seed, no_tool=args.no_tool)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    splits = collections.Counter(i["split"] for i in items)
    print(f"wrote {len(items)} questions to {out} ({splits['train']} train, {splits['test']} test)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
