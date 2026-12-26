# Moving off GPT: a fine-tuned small model

The goal is to answer with a small open model you host yourself, so the
per-question cost is only your own hardware. The agent already speaks the
OpenAI chat protocol with tool calling, which vLLM, Ollama, llama.cpp and
LM Studio all serve, so switching model is configuration only:

```bash
FOOTQA_LLM_BASE_URL=http://localhost:8080/v1   # your server
FOOTQA_MODEL=local                             # the model name it serves
```

The plan has three stages, and each one stands on its own:

1. **Measure.** Score candidate models on the same questions as the
   current one (`scripts/eval_routing.py` for skill choice,
   `scripts/smoke_test.py` for full answers).
2. **Collect data.** Log real conversations and likes/dislikes while still
   on GPT (`FOOTQA_TRACE_DIR`), and distill a strong model's answers to
   synthetic questions (`scripts/distill.py`).
3. **Fine-tune and switch.** Train a LoRA adapter on that data, check it
   beats its base on the held-out eval, and serve it.

An off-the-shelf small model may already be good enough after stage 1, in
which case you stop there.

## What a small model gets wrong here

The hard part for a small model is choosing a skill and its arguments: 12
tools, about 40 parameters, team spellings and season formats. Writing the
answer from a JSON result is easy by comparison. So the eval scores the first
step (which skills, which arguments) on synthetic questions whose correct
calls are known; see `synth.py` and `grading.py`.

Measured on CPU (4 vCPU, no GPU) with Qwen3-4B-Instruct-2507 Q4_K_M under
llama.cpp, on the test split of `eval_routing.py`:

| | Result |
|---|---|
| Right skills | 85% (69/81) |
| Right skills and arguments | 63% (51/81) |
| Reading the fixed 4.7k-token prompt (first question after a restart) | ~85 s (~50 tokens/s) |
| Writing | ~4 tokens/s: 10–30 s per tool call, 1–2 min per full answer |

The questions were the 81 test-split questions (phrasings not used for
training), at temperature 0. Three of the misses came from a phrasing that has
since been replaced as ambiguous ("X vs Y season records" reads like a
head-to-head). Two full questions run through the agent were both answered
correctly (Arsenal's 90 points in 2003-04; Liverpool v Everton since 2015).

The misses are the kind fine-tuning fixes:
- **unrequested filters:** the latest season added to all-time questions,
  `min_margin=5` on "biggest win", explicit date ranges;
- **the wrong skill:** `record_vs_opponents` for "how have X fared against Y",
  `league_table` or `match_search` for one team's home/away record;
- **a missing `sort_by`** on "who has the best record against X".

The same eval has not yet been run on the current GPT model. Run
`python scripts/eval_routing.py --json eval-gpt.json` for the baseline.

So an off-the-shelf 4B model is usable but makes mistakes, and on a small CPU
server it is too slow for interactive use. Plan for a GPU, or many more CPU
cores, before switching.

## 1. Measure

```bash
# a candidate model, served locally
python scripts/eval_routing.py --base-url http://localhost:8080/v1 --model local --json eval-local.json -v
# the current model, same questions
python scripts/eval_routing.py --json eval-gpt.json
# full answers
python scripts/smoke_test.py --base-url http://localhost:8080/v1 --model local
```

`--regrade eval.json` re-scores a saved run without calling the model.

### Serving a model

| Hardware | Server | Model size | Notes |
|---|---|---|---|
| CPU only | llama.cpp (`docker compose --profile local-llm up -d`), Ollama | 1.7B–4B, Q4 GGUF | Slow; see the timings above |
| 1 GPU, 8–12 GB | llama.cpp or Ollama with GPU offload, or vLLM with an AWQ quant | 4B–8B | Answers in a few seconds |
| 1 GPU, 16–24 GB | vLLM: `vllm serve Qwen/Qwen3-4B-Instruct-2507 --enable-auto-tool-choice --tool-call-parser hermes` | 4B–8B in bf16 | Fastest; batches many users |

With the bundled llama.cpp service, put the GGUF in `./models` and set
`FOOTQA_LLM_BASE_URL=http://llm:8080/v1`, `FOOTQA_MODEL=local` and
`LLM_GGUF=<file name>` in `.env`. `--jinja` (already set) is what enables
tool calling. If a server returns tool calls as text (`<tool_call>{...}`)
instead of structured calls, the agent parses them anyway.

The system prompt and the 12 skill schemas come to about 4.7k tokens, and
they are the same for every question. llama.cpp and vLLM cache that prefix,
so only the first question after a restart pays for it (and the date in the
system prompt changes it once a day).

Candidates to try, all with tool-calling chat templates: Qwen3-4B-Instruct-2507
(Apache 2.0, the default above), Qwen3-1.7B / Qwen3-8B, Llama 3.2 3B, Phi-4-mini,
SmolLM3-3B. Newer small models come out often, so check what is current.

## 2. Collect data

**Real conversations.** Set `FOOTQA_TRACE_DIR=/data/traces` on the server.
Every LLM answer is written as one JSON line with the full conversation
(system prompt, tool calls, tool results, answer), and the thumbs up/down
buttons appear under answers and go to `feedback.jsonl`. These contain users'
questions, so turn it on only where you may keep them.

**Distillation.** Have a strong model answer a large set of synthetic
questions, and keep only the runs whose tool calls match the gold calls:

```bash
python scripts/generate_questions.py --per-template 150 --seed 7 --out data/synth/distill.jsonl
python scripts/distill.py --questions data/synth/distill.jsonl --out data/traces --workers 4
```

That is about 3,900 questions, of which distill.py uses the ~2,700 in the
train split, at roughly 10k tokens each (most of it the cached prompt prefix). Check current pricing before a large run, and the
provider's terms: some forbid training models on their outputs. A large open
model served through an OpenAI-compatible API also works as the teacher
(`--base-url`, `--model`).

**Build the training set:**

```bash
python scripts/build_sft_dataset.py --traces data/traces /path/to/server/traces --out data/sft
```

Disliked answers, failed runs, unverified distilled runs and duplicate
questions are dropped (it prints counts by reason). Questions in the eval's
test split are always excluded. `--require-like` keeps only liked app
answers.

## 3. Fine-tune and switch

This needs a GPU: one 24 GB card (an A10, L4, RTX 4090, or a rented cloud
instance) trains a 4B LoRA on a few thousand conversations (about 5k tokens
each, mostly the prompt) in a few hours. That is an estimate: this repository's
training run was only checked end to end on CPU with a 0.6B model.

```bash
pip install -r training/requirements-train.txt
python training/finetune_lora.py --base Qwen/Qwen3-4B-Instruct-2507 \
    --train data/sft/train.jsonl --val data/sft/val.jsonl --out runs/footqa-4b
# 12-16 GB cards: add --qlora (and --batch-size 1 --grad-accum 16)
```

Loss is computed only on the model's own turns after the user's question
(its tool calls and its answer), not on the system prompt, schemas or tool
results.

**Serve it:**

```bash
# vLLM can load the adapter directly
vllm serve Qwen/Qwen3-4B-Instruct-2507 --enable-lora --lora-modules footqa=runs/footqa-4b \
    --enable-auto-tool-choice --tool-call-parser hermes
# FOOTQA_MODEL=footqa

# or merge it and convert to GGUF for llama.cpp / Ollama
python training/finetune_lora.py --merge runs/footqa-4b --base Qwen/Qwen3-4B-Instruct-2507 --out runs/footqa-4b-merged
python llama.cpp/convert_hf_to_gguf.py runs/footqa-4b-merged --outfile models/footqa-4b-f16.gguf
llama.cpp/build/bin/llama-quantize models/footqa-4b-f16.gguf models/footqa-4b-Q4_K_M.gguf Q4_K_M
```

**Switch when it is good enough:** run `eval_routing.py` (test split) and
`smoke_test.py` against the fine-tuned model, its base and the current GPT
model. Keep the traces running after the switch; disliked answers show what
to fix in the next round.

## Files

| File | What it does |
|---|---|
| `synth.py` | Question templates and gold calls |
| `grading.py` | Compares predicted calls with gold, by meaning |
| `sft.py` | Filters traces and converts them to chat-format training records |
| `finetune_lora.py` | LoRA / QLoRA training with assistant-only loss; adapter merging |
| `../core/traces.py` | Trace and feedback logging |
| `../scripts/generate_questions.py`, `eval_routing.py`, `distill.py`, `build_sft_dataset.py` | Command-line entry points |
