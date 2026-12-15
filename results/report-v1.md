# LoRA before/after report v1 — Blue Peak Coffee Roasters (fictional)

Real run: Dec 15, 2026, Google Colab free T4 GPU.
Base model: `Qwen/Qwen2.5-1.5B-Instruct`
Config v1: LoRA r=16, alpha=32, dropout 0.05, lr 2e-4, 8 epochs,
effective batch 16, 40 train / 20 val / 20 held-out test rows.
Trainable parameters: 18,464,768 of 1,562,179,072 (1.1820%).

## Training log (validation, per epoch)

- Eval loss: 2.393 (epoch 1) -> 0.4148 (epoch 8)
- Eval mean token accuracy: 54.25% -> 90.5%

## Held-out test (20 questions, phrasings never seen in training)

| Metric | Before (base) | After (base + LoRA) |
|---|---|---|
| Format compliance | 100% | 100% |
| Keyword-match accuracy | 0% | 0% |
| Mean keyword score | 0.08 | 0.12 |

Keyword-match accuracy is a proxy: share of answers containing ALL
expected keywords. It is not a human judgement of correctness.

## What actually happened

Format was learned perfectly (and the base model already followed it).
Facts were NOT memorised: replies were fluent, plausible hallucinations
in perfect JSON. Examples:

- Founded year: expected 2018, answered "Blue Peak opened its first
  store in 2013."
- Founders: expected Maya Chen and Jordan Okafor, answered invented
  "founder Joe Schmitz".
- Austin hours: expected 8am to 6pm, answered "open daily from 8am
  to 5pm."
- Signature coffee: expected Summit Blend (Ethiopia/Colombia, $18),
  answered an invented "medium roast Colombian washed Arabica".
- Flagship: expected Portland 7am-6pm, answered an invented Seattle
  street address.

## Diagnosis (see README "v1 result and diagnosis")

1. Only 2 training phrasings per fact (40 rows) and only 24 optimiser
   steps total — far too little exposure to stamp in 20 new facts.
2. Loss-masking bug: conversational `messages` data in TRL trains on
   every token (system + question + answer) unless masking is set, so
   most of the loss was boilerplate. That is why eval token accuracy
   looked great (90.5%) while facts stayed at 0% — JSON scaffolding
   and common words dominate token counts; fact tokens are a minority.
3. Keyword scoring was also stricter than necessary on surface forms
   ("7 am" vs "7am"), a minor effect next to 1 and 2.

Lesson: LoRA teaches style/format readily; memorising facts from a
handful of examples is hard, and RAG is the right tool when facts must
be correct and current. v2 (160 train rows, completion-only loss,
rank 32, lr 3e-4, 12 epochs, effective batch 8) tests how far more
exposure + correct masking gets. No v2 numbers exist until it is run.
