"""Honest before/after evaluation on the held-out test questions.

Runs the SAME 20 held-out questions through:
  1. the base model alone            ("before")
  2. the base model + LoRA adapter   ("after")
and scores both with src/scoring.py: format compliance and keyword-match
accuracy, reported separately, never merged.

WHERE THIS RUNS: the same free GPU as training (it loads the model twice).
If the adapter folder does not exist yet, the script says so plainly and
exits — it never invents "after" numbers.

Run:
    python src/evaluate.py --adapter outputs/blue-peak-lora
Writes results/results.json and results/report.md
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from facts import SYSTEM_PROMPT  # noqa: E402
from scoring import score_reply, summarise  # noqa: E402


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def generate_answers(model, tokenizer, questions):
    """Greedy decoding (temperature 0): same input -> same output, so the
    before/after comparison is about the adapter, not sampling luck."""
    import torch

    answers = []
    for q in questions:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": q},
        ]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=160, do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        answers.append(tokenizer.decode(new_tokens, skip_special_tokens=True))
    return answers


def run_one(label, model, tokenizer, test_rows):
    questions = [r["question"] for r in test_rows]
    raws = generate_answers(model, tokenizer, questions)
    scored = []
    for row, raw in zip(test_rows, raws):
        s = score_reply(raw, row["expected_keywords"])
        scored.append({
            "fact_id": row["fact_id"],
            "question": row["question"],
            "raw_reply": raw,
            "ground_truth": row["ground_truth"],
            **s,
        })
    summary = summarise(scored)
    print(f"{label}: format={summary['format_compliance']:.0%}  "
          f"keyword-match accuracy={summary['keyword_match_accuracy']:.0%}  "
          f"mean keyword score={summary['mean_keyword_score']:.2f}")
    return {"summary": summary, "rows": scored}


def write_report(results, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))

    b, a = results["before"]["summary"], results["after"]["summary"]
    lines = [
        "# LoRA before/after report — Blue Peak Coffee Roasters (fictional)",
        "",
        f"Base model: `{results['base_model']}`  ",
        f"Held-out test questions: {b['n']} (phrasings never seen in training)",
        "",
        "| Metric | Before (base) | After (base + LoRA) |",
        "|---|---|---|",
        f"| Format compliance | {b['format_compliance']:.0%} | {a['format_compliance']:.0%} |",
        f"| Keyword-match accuracy | {b['keyword_match_accuracy']:.0%} | {a['keyword_match_accuracy']:.0%} |",
        f"| Mean keyword score | {b['mean_keyword_score']:.2f} | {a['mean_keyword_score']:.2f} |",
        "",
        "Keyword-match accuracy is a proxy: share of answers containing ALL "
        "expected keywords. It is not a human judgement of correctness.",
        "",
        "## Per-question detail (after)",
        "",
    ]
    for r in results["after"]["rows"]:
        mark = "OK " if r["fully_correct"] and r["format_ok"] else "MISS"
        lines.append(f"- [{mark}] {r['question']}")
        lines.append(f"  - reply: `{r['raw_reply'].strip()[:200]}`")
        lines.append(f"  - expected: {r['ground_truth']}")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote {out_dir / 'results.json'} and {out_dir / 'report.md'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", default="outputs/blue-peak-lora")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()

    adapter = Path(args.adapter)
    if not adapter.exists():
        raise SystemExit(
            f"No adapter found at {adapter}. Training has not been run yet — "
            "run src/train_lora.py on a free GPU first (see README.md). "
            "No results were generated."
        )

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise SystemExit("No GPU found — run this on Colab/Kaggle (see README.md).")

    test_rows = load_jsonl(Path(args.data_dir) / "test.jsonl")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.float16, device_map="auto"
    )
    base.eval()

    before = run_one("BEFORE (base only)", base, tokenizer, test_rows)

    # Attach the sticky notes to the same frozen book.
    adapted = PeftModel.from_pretrained(base, str(adapter))
    adapted.eval()
    after = run_one("AFTER  (base + LoRA)", adapted, tokenizer, test_rows)

    write_report(
        {"base_model": args.base_model, "before": before, "after": after},
        Path(args.results_dir),
    )


if __name__ == "__main__":
    main()
