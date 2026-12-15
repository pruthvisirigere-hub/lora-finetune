"""LoRA fine-tune a small open model on the Blue Peak dataset.

WHERE THIS RUNS: a free GPU (Google Colab or Kaggle). It will NOT run on a
CPU-only laptop in any reasonable time, and it is not meant to. See README.md
for click-by-click Colab steps, or open notebooks/lora_colab.ipynb.

WHAT LoRA DOES, IN ONE PARAGRAPH:
The base model (Qwen2.5-1.5B-Instruct, ~1.5 billion numbers) stays frozen —
we never change its weights. Instead we attach small trainable "adapter"
matrices to some of its layers and train only those. Analogy: the base model
is a printed book; LoRA is sticky notes in the margins. The book is untouched,
the notes carry everything new, and you can peel them off to get the original
back. That is why training is cheap: we update only ~1-2% of the numbers
(v1 rank 16: 1.1820%; v2 rank 32: roughly double).

Run (on the GPU machine, after `pip install -r requirements-gpu.txt`):
    python src/make_dataset.py
    python src/train_lora.py
Output: outputs/blue-peak-lora/  (the adapter — a few tens of MB)
"""

import argparse
import json
from pathlib import Path

# --------------------------------------------------------------------------
# THE KNOBS. Every value here is a choice you should be able to defend.
# --------------------------------------------------------------------------
CONFIG = {
    # Small enough for a free T4 GPU (16GB), capable enough to learn format.
    "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
    # LoRA rank: the size of each sticky note. Higher rank = more capacity
    # to learn, more parameters, more overfitting risk on a tiny dataset.
    # v1 used 16 and learned format but not facts; v2 doubles to 32 for
    # more memorisation capacity (still only ~2.4% of parameters).
    "lora_r": 32,
    # Alpha scales how strongly the adapter's output is applied
    # (effective scale = alpha / r). Setting alpha = 2*r is the common
    # recipe; here that gives a scale of 2 (v2: 64/32).
    "lora_alpha": 64,
    # Dropout inside the adapter. v1 used 0.05 to avoid over-memorising;
    # but memorising 20 facts IS the v2 goal, and dropout was working
    # against it, so v2 turns it off. Validation loss still guards us.
    "lora_dropout": 0.0,
    # Which layers get sticky notes: the attention projections (q,k,v,o)
    # and the MLP projections (gate, up, down). Covering all of them is the
    # modern default; attention-only is the older, weaker recipe.
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj",
                       "gate_proj", "up_proj", "down_proj"],
    # Learning rate: how big each update step is. LoRA tolerates (and needs)
    # a much higher rate than full fine-tuning. v1's 2e-4 with only 24
    # total steps was too gentle to stamp in facts; v2 uses 3e-4 with
    # many more steps (160 rows, effective batch 8, 12 epochs:
    # 160/8=20 steps/epoch x 12 = 240 steps, 10x v1's update count).
    "learning_rate": 3e-4,
    # Epochs: full passes over the training set. v1: 8 epochs x 40 rows.
    # v2: 12 epochs x 160 rows. Fact memorisation needs repeated exposure;
    # watch val loss per epoch — if it rises while train loss falls, we
    # are overfitting phrasing and should stop earlier next run.
    "num_train_epochs": 12,
    # Rows per step. Small dataset + small model: 4 fits easily on a T4.
    "per_device_train_batch_size": 4,
    # Gradient accumulation: pretend the batch is bigger by adding up
    # gradients before updating. v1 effective batch was 4*4=16, giving
    # only 24 updates total — too few. v2: 4*2=8 effective batch, so
    # 20 updates/epoch and 240 over training.
    "gradient_accumulation_steps": 2,
    # Longest sequence (tokens). Our examples are short; 512 is plenty and
    # keeps memory low. Anything longer would be truncated.
    "max_seq_length": 512,
    # Fixed seed so the run is reproducible.
    "seed": 42,
}


def to_prompt_completion(row):
    """Convert a chat row to TRL prompt-completion format.

    WHY (the v1 bug): with a plain conversational `messages` dataset,
    SFTTrainer computes loss on EVERY token — system prompt, question,
    and answer — unless assistant_only_loss=True (which needs special
    chat-template markers Qwen2.5 may not carry). In v1 most of the loss
    was therefore boilerplate the model already knew, diluting the
    fact-bearing answer tokens; eval token accuracy hit 90.5% while
    held-out facts stayed at 0%. Prompt-completion format masks the
    prompt by default, so loss is computed ONLY on the assistant reply.
    Chat template consistency: TRL applies the same tokenizer chat
    template here that evaluate.py applies with add_generation_prompt,
    and the completion is the assistant message, so train/eval prompts
    match exactly.
    """
    msgs = row["messages"]
    return {"prompt": msgs[:-1], "completion": [msgs[-1]]}


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs/blue-peak-lora")
    parser.add_argument("--base-model", default=CONFIG["base_model"])
    args = parser.parse_args()

    # Imports live here so that `--help` and the CPU tests never need torch.
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise SystemExit(
            "No GPU found. This script is meant for a free Colab/Kaggle GPU — "
            "see README.md. (Training on CPU would take hours.)"
        )

    train_rows = load_jsonl(Path(args.data_dir) / "train.jsonl")
    val_rows = load_jsonl(Path(args.data_dir) / "val.jsonl")
    print(f"train rows: {len(train_rows)}  val rows: {len(val_rows)}")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # float16: half-precision numbers, half the memory. NOTE: the free
    # Colab T4 (compute capability 7.5) does NOT support bf16 in TRL's
    # kernels — v1 crashed on exactly that. fp16 is the T4-safe choice.
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.float16, device_map="auto"
    )
    model.config.use_cache = False  # required while training with adapters

    # The sticky notes themselves.
    lora_config = LoraConfig(
        r=CONFIG["lora_r"],
        lora_alpha=CONFIG["lora_alpha"],
        lora_dropout=CONFIG["lora_dropout"],
        target_modules=CONFIG["target_modules"],
        task_type="CAUSAL_LM",  # we are training a text-generating model
    )

    # SFTTrainer (from TRL) applies the model's chat template. We feed it
    # prompt-completion rows (see to_prompt_completion) so the loss is
    # masked to the assistant's reply only — the v1 fix.
    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(
            output_dir=args.output_dir,
            num_train_epochs=CONFIG["num_train_epochs"],
            per_device_train_batch_size=CONFIG["per_device_train_batch_size"],
            gradient_accumulation_steps=CONFIG["gradient_accumulation_steps"],
            learning_rate=CONFIG["learning_rate"],
            lr_scheduler_type="cosine",   # ease the step size down over time
            warmup_steps=2,               # ramp up gently for the first steps
            logging_steps=5,              # print loss every 5 steps
            eval_strategy="epoch",        # check val loss once per epoch
            save_strategy="no",           # we save the final adapter ourselves
            fp16=True,
            max_length=CONFIG["max_seq_length"],
            seed=CONFIG["seed"],
            report_to=[],                 # no external tracking accounts needed
        ),
        train_dataset=Dataset.from_list(
            [to_prompt_completion(r) for r in train_rows]
        ),
        eval_dataset=Dataset.from_list(
            [to_prompt_completion(r) for r in val_rows]
        ),
        peft_config=lora_config,
        processing_class=tokenizer,
    )

    # Show the headline number: how few parameters actually train.
    trainer.model.print_trainable_parameters()

    trainer.train()

    # Save ONLY the adapter (the sticky notes), not a copy of the whole book.
    trainer.model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"\nAdapter saved to {args.output_dir}")
    print("Next: python src/evaluate.py --adapter", args.output_dir)


if __name__ == "__main__":
    main()
