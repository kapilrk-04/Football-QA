"""LoRA fine-tuning of a small open model on the SFT set from build_sft_dataset.py.

Loss is computed only on what the model must learn to write: the assistant
turns after the last user message (its tool calls and its final answer). The
system prompt, tool schemas, the user's question and tool results are context.

    pip install -r training/requirements-train.txt

    # one GPU with >= 16 GB (a 4B model in bf16 with LoRA)
    python training/finetune_lora.py --base Qwen/Qwen3-4B-Instruct-2507 \\
        --train data/sft/train.jsonl --val data/sft/val.jsonl --out runs/footqa-4b

    # smaller GPUs: --qlora loads the base in 4 bit (needs bitsandbytes)
    python training/finetune_lora.py --base Qwen/Qwen3-4B-Instruct-2507 --qlora ...

    # merge the adapter into the base for serving (vLLM, or convert to GGUF)
    python training/finetune_lora.py --merge runs/footqa-4b --base Qwen/Qwen3-4B-Instruct-2507 --out runs/footqa-4b-merged

Any chat model with a tool-calling chat template works as --base (Qwen3,
Llama 3.x, SmolLM3, Phi-4-mini...). Serving and evaluation: see
training/README.md.
"""
import argparse
import json
import math
import random
import sys
from typing import Any, Dict, List, Optional, Tuple

IGNORE = -100


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


_EOT_CACHE: Dict[int, str] = {}


def end_of_turn_marker(tokenizer) -> str:
    """The text the chat template puts after an assistant message, e.g.
    "<|im_end|>" (Qwen, SmolLM) or "<|eot_id|>" (Llama 3)."""
    key = id(tokenizer)
    if key not in _EOT_CACHE:
        probe = "FOOTQA_PROBE_7319"
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": "hi"}, {"role": "assistant", "content": probe}], tokenize=False
        )
        tail = text[text.rindex(probe) + len(probe):].strip()
        if not tail:
            raise ValueError("chat template adds nothing after an assistant message; cannot find turn ends")
        _EOT_CACHE[key] = tail.split()[0] if tokenizer.eos_token is None or tokenizer.eos_token not in tail else tokenizer.eos_token
    return _EOT_CACHE[key]


def trainable_spans(tokenizer, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]]) -> Tuple[str, List[Tuple[int, int]]]:
    """The rendered conversation and the character spans to train on.

    Each assistant turn after the last user message is a span. It starts
    where the conversation up to that turn, rendered with the generation
    prompt, ends, and runs to the template's end-of-turn marker inclusive.
    (Rendering up to and including the turn is not used to find the end:
    some templates, Qwen3's among them, render the last message differently.)"""
    def render(msgs, gen):
        return tokenizer.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=gen)

    full = render(messages, False)
    eot = end_of_turn_marker(tokenizer)
    last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
    spans = []
    for i in range(last_user + 1, len(messages)):
        if messages[i]["role"] != "assistant":
            continue
        before = render(messages[:i], True)
        if not full.startswith(before):
            raise ValueError("chat template output is not prefix-stable; cannot locate assistant turns")
        stop = full.find(eot, len(before))
        if stop < 0:
            raise ValueError(f"no end-of-turn marker {eot!r} after assistant turn {i}")
        spans.append((len(before), stop + len(eot)))
    return full, spans


def encode(tokenizer, record: Dict[str, Any], max_len: int) -> Optional[Dict[str, List[int]]]:
    text, spans = trainable_spans(tokenizer, record["messages"], record.get("tools"))
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    labels = []
    for tok_id, (start, end) in zip(enc["input_ids"], enc["offset_mapping"]):
        inside = any(s <= start and end <= e for s, e in spans) and end > start
        labels.append(tok_id if inside else IGNORE)
    if len(enc["input_ids"]) > max_len:
        return None  # too long: dropping beats training on a cut-off answer
    if all(lab == IGNORE for lab in labels):
        return None
    return {"input_ids": enc["input_ids"], "labels": labels}


class Collator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch):
        import torch

        width = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), width), self.pad_id, dtype=torch.long)
        labels = torch.full((len(batch), width), IGNORE, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[i, :n] = torch.tensor(b["input_ids"])
            labels[i, :n] = torch.tensor(b["labels"])
            mask[i, :n] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": mask}


def make_trainer_class():
    import torch.nn.functional as F
    from transformers import Trainer

    class AssistantOnlyTrainer(Trainer):
        """Applies the LM head only where there is a label. A conversation is
        ~5k tokens but only a few hundred are the model's own; computing
        logits over a 150k vocabulary for every position would cost gigabytes
        for nothing."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # The loss below is a per-batch mean, so let Trainer divide it by
            # the gradient accumulation steps.
            self.model_accepts_loss_kwargs = False

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs["labels"][:, 1:]
            base = model.get_base_model() if hasattr(model, "get_base_model") else model
            hidden = base.model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]).last_hidden_state
            keep = labels != IGNORE
            logits = base.lm_head(hidden[:, :-1][keep]).float()
            loss = F.cross_entropy(logits, labels[keep])
            return (loss, {"loss": loss}) if return_outputs else loss

    return AssistantOnlyTrainer


def encode_all(tokenizer, records, max_len: int, label: str):
    out, skipped = [], 0
    for rec in records:
        ex = encode(tokenizer, rec, max_len)
        if ex is None:
            skipped += 1
        else:
            out.append(ex)
    print(f"{label}: {len(out)} examples ({skipped} skipped: longer than {max_len} tokens or nothing to learn)")
    return out


def train(args) -> None:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments

    tokenizer = AutoTokenizer.from_pretrained(args.base)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_ds = encode_all(tokenizer, load_jsonl(args.train), args.max_len, "train")
    val_ds = encode_all(tokenizer, load_jsonl(args.val), args.max_len, "val") if args.val else None
    if not train_ds:
        sys.exit("no training examples")

    use_cuda = torch.cuda.is_available()
    bf16 = use_cuda and torch.cuda.is_bf16_supported()
    kwargs: Dict[str, Any] = {"dtype": torch.bfloat16 if bf16 else (torch.float16 if use_cuda else torch.float32)}
    if args.qlora:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16,
        )
    model = AutoModelForCausalLM.from_pretrained(args.base, **kwargs)
    if args.qlora:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    elif args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ))
    model.print_trainable_parameters()

    steps_per_epoch = math.ceil(len(train_ds) / (args.batch_size * args.grad_accum))
    total_steps = args.max_steps or math.ceil(steps_per_epoch * args.epochs)
    targs = TrainingArguments(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps or -1,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, int(0.05 * total_steps)),
        logging_steps=max(1, steps_per_epoch // 20),
        eval_strategy="epoch" if val_ds else "no",
        save_strategy="epoch",
        save_total_limit=2,
        bf16=bf16,
        fp16=use_cuda and not bf16,
        report_to="none",
        remove_unused_columns=False,
        prediction_loss_only=True,
        seed=args.seed,
    )
    trainer = make_trainer_class()(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds, data_collator=Collator(tokenizer.pad_token_id))
    trainer.train()
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"adapter saved to {args.out}")


def merge(args) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(base, args.merge).merge_and_unload()
    model.save_pretrained(args.out, safe_serialization=True)
    AutoTokenizer.from_pretrained(args.merge).save_pretrained(args.out)
    print(f"merged model saved to {args.out}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", required=True, help="Hugging Face model id or local path")
    p.add_argument("--train", default="data/sft/train.jsonl")
    p.add_argument("--val")
    p.add_argument("--out", required=True)
    p.add_argument("--merge", metavar="ADAPTER_DIR", help="merge this adapter into --base and save to --out")
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--max-steps", type=int, help="stop early (smoke runs)")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-len", type=int, default=12288, help="tool schemas alone are ~4k tokens")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--qlora", action="store_true")
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    random.seed(args.seed)
    merge(args) if args.merge else train(args)


if __name__ == "__main__":
    main()
