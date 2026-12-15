# lora-finetune — teach a small model new facts + a strict format, then prove it

> **Status: v1 and v2 both run Dec 15, 2026 (free Colab T4).**
> v1 (rank 16, 40 train rows): held-out format 100% -> 100%,
> keyword-match accuracy 0% -> 0%, mean keyword score 0.08 -> 0.12.
> v2 (rank 32, 160 train rows, completion-only loss): held-out format
> 100% -> 100%, keyword-match accuracy 0% -> 70% (14/20), mean
> keyword score 0.13 -> 0.77. Full reports: `results/report-v1.md`
> and `results/report-v2.md`. Diagnosis and v2 changes below.

## The whole picture first

**The problem.** A general AI model knows nothing about Blue Peak Coffee
Roasters (a fictional company from my llm-eval-harness project), and even if
you tell it the facts in a prompt, it answers in whatever shape it likes.
Real products need both: correct facts *and* a strict output format a
program can parse.

**What LoRA is.** Fine-tuning normally means retraining every number
("weight") in a model — expensive, needs big GPUs. **LoRA** (Low-Rank
Adaptation) freezes the base model completely and trains only small extra
matrices — "adapters" — attached to some layers.

Analogy: the base model is a **printed book**. Full fine-tuning reprints the
whole book with edits. LoRA is **sticky notes in the margins**: the book is
untouched, the notes carry everything new, they are tiny compared to the
book, and you can peel them off to get the original back. We train about
1-2% of the model's numbers (1.1820% in the v1 run), which is why a
free GPU is enough.

**What this project does.** LoRA fine-tune `Qwen/Qwen2.5-1.5B-Instruct`
(a small open model, ~1.5B parameters) to answer questions about Blue Peak
in exactly this JSON shape, nothing else:

```json
{"answer": "...", "source": "Blue Peak KB"}
```

Then measure — honestly — whether it worked: the same 20 **held-out**
questions (phrasings never seen in training) go through the base model
alone ("before") and base + adapter ("after"), scored on **format
compliance** and **keyword-match accuracy** separately. Same scoring
philosophy as llm-eval-harness: keyword match is a labelled proxy, format
and correctness are never merged into one number.

## Project map — what each piece teaches

| Piece | File | What it teaches |
|---|---|---|
| Facts + held-out phrasings | `src/facts.py` | Dataset design: teach facts, test on *new wordings* so you measure learning, not memorising question strings |
| Dataset builder | `src/make_dataset.py` | Train/val/test splits, seeded reproducibility, leakage checks |
| Scoring | `src/scoring.py` | Separating format compliance from correctness; honest proxy metrics |
| Training | `src/train_lora.py` | LoRA config (rank, alpha, target modules), learning rate, epochs, batching, fp16 (T4 has no bf16 support) — every knob commented in plain language |
| Evaluation | `src/evaluate.py` | Before/after on identical held-out questions, greedy decoding, results JSON + report |
| Tests | `tests/test_dataset_and_scoring.py` | CPU-only tests: no test leakage, deterministic splits, scoring edge cases |
| Notebook | `notebooks/lora_colab.ipynb` | The whole run, click-by-click, on a free Colab GPU |
| Study guide | `STUDY.md` | Explain-back questions + quiz per stage |

Dataset sizes: v1 was **40 train / 20 validation / 20 test** rows from
20 facts; **v2 is 160 train / 20 validation / 20 test** (8 training
phrasings per fact). Still tiny on purpose — the skill being proven is
the *method* (design → train → measure honestly), not dataset scale.

## v1 result and diagnosis (the honest part)

v1 trained fine and the training log looked great — eval loss down,
token accuracy up to 90.5%. The held-out test told the truth: perfect
JSON format, fluent answers, **wrong facts** (founded "2013" not 2018;
invented founder "Joe Schmitz" instead of Maya Chen and Jordan Okafor;
Austin closing "5pm" not 6pm). Keyword accuracy 0% before and after.

Why, in order of importance:

1. **Too little exposure.** 2 training phrasings per fact, effective
   batch 16, 8 epochs = only **24 optimiser steps**. Nowhere near enough
   to stamp 20 brand-new facts into a model.
2. **Loss-masking bug.** TRL's SFTTrainer with a conversational
   `messages` dataset computes loss on *every* token — system prompt,
   question, and answer — unless masking is configured. Most tokens are
   boilerplate the model already knows, so the fact-bearing answer
   tokens were diluted. That is exactly how eval token accuracy can hit
   90.5% while facts stay at 0%: JSON scaffolding is easy, "2018" is
   one token among many. **v2 fix:** prompt-completion format, which
   masks the prompt by default so loss lands only on the assistant
   reply (see `to_prompt_completion` in `src/train_lora.py`).
3. **Scoring strictness** (minor): "7 am" missed the "7am" keyword.
   v2 scoring accepts equivalent surface forms; it still requires
   every fact element.

**The interview lesson:** LoRA teaches *style and format* readily;
*memorising facts* from a handful of examples is hard and unreliable.
When facts must be correct and current, **RAG is the right tool** —
retrieve the fact at answer time instead of hoping weights stored it.
Fine-tune for behaviour, retrieve for knowledge; they compose.

**v2 changes:** 160 train rows (8 phrasings/fact, test phrasings still
held out), completion-only loss, rank 32 / alpha 64, dropout 0,
lr 3e-4, 12 epochs, effective batch 8 (= 240 optimiser steps, 10x v1).
Two Colab fixes from v1 are baked in: `warmup_steps=2` (newer TRL
dropped `warmup_ratio`) and fp16 instead of bf16 (free T4, compute
capability 7.5, cannot do bf16 in TRL's kernels).

**v2 outcome (real run, Dec 15, 2026):** held-out keyword-match
accuracy 0% -> **70% (14/20)**, mean keyword score 0.13 -> 0.77,
format 100% before and after. The 6 remaining misses are mostly
fact-confusion between similar facts (founders vs market-stall origin,
signature blend vs darkest roast, decaf blended with cold brew) —
nearby facts blur in weights, which is precisely why exact facts
belong in RAG. Full report: `results/report-v2.md`.

## How to run it (free GPU, ~15 minutes of clicking)

Training needs a GPU. Your laptop doesn't have one; Google Colab and Kaggle
both lend one free. Easiest path: the notebook.

### Option A — Colab notebook (recommended)

1. Go to <https://colab.research.google.com> and sign in with your Google account.
2. **File → Upload notebook** → choose `notebooks/lora_colab.ipynb` from this project.
3. **Runtime → Change runtime type → T4 GPU → Save.** (This is the step
   everyone forgets. Without it, training crawls on CPU.)
4. Upload this project folder when the notebook asks (it has a cell with an
   upload button), or clone it from GitHub if you've pushed it.
5. **Runtime → Run all.** Then just watch: install → dataset → train
   (watch the loss go down) → evaluate → download the adapter + report.
6. Bring `results/report.md` back — those are your real before/after numbers.

### Option B — Kaggle

1. <https://www.kaggle.com> → **Create → New Notebook**.
2. Right sidebar: **Accelerator → GPU T4 x2** (or P100), **Internet → On**.
3. Upload the project as a dataset or clone from GitHub, then run the same
   commands as below.

### Option C — any machine with a GPU

```bash
pip install -r requirements-gpu.txt
python src/make_dataset.py
python src/train_lora.py
python src/evaluate.py --adapter outputs/blue-peak-lora
```

### CPU-only parts (any laptop)

```bash
python src/make_dataset.py        # rebuild datasets (deterministic)
python -m pytest tests/ -q        # 17 tests, no GPU/torch needed
```

## How to read the results (once they exist)

`results/report.md` shows before vs after on the 20 held-out questions.
Actual numbers: v1 in `results/report-v1.md` (format 100%, facts 0%),
v2 in `results/report-v2.md` (format 100%, keyword-match 70%).
**Whatever the numbers are, they get reported as-is** — v2's remaining
fact-confusion misses strengthen the "RAG for facts" conclusion rather
than weaken the project.

## Interview say-it lines (real numbers, Dec 15, 2026 runs)

- "I LoRA fine-tuned a 1.5B open model instead of full fine-tuning: base
  weights frozen, adapters on the attention and MLP projections,
  ~1-2% of parameters trainable, so it ran on a free T4."
- "My first run is the interesting part: eval loss fell and token
  accuracy hit 90.5%, but held-out fact accuracy stayed 0%. I traced it
  to loss masking — conversational data trains on every token, so
  boilerplate diluted the fact tokens — plus only 24 optimiser steps.
  v2 fixed the masking, quadrupled phrasings per fact, and went to 240
  steps — held-out keyword-match accuracy went 0% to 70% (14/20),
  mean keyword score 0.13 to 0.77, format 100% throughout."
- "The 6 remaining misses are fact-confusion between similar facts —
  founders answered with the market-stall origin, signature blend with
  the darkest roast. Nearby facts blur in weights; that is why I would
  retrieve exact facts with RAG instead of memorising them." 
- "The lesson I took: LoRA teaches format and behaviour well; facts
  belong in RAG. I would not fine-tune to memorise a knowledge base."
- "I designed the dataset so the test set uses different phrasings of the
  same facts — that measures whether the model learned the fact or just
  memorised a question string. A leakage test enforces it."
- "I measured before vs after on identical held-out questions, scoring
  format compliance and keyword-match accuracy separately, because a right
  answer in an unparseable format still breaks a real product."
- "Keyword match is a proxy and I label it that way; the next step would be
  an LLM-as-judge pass with hand-checking, like my eval harness project."
- "LoRA vs RAG: I used RAG in CodeRAG when facts change often and need
  citations; fine-tuning fits when behaviour/format must be baked in and
  facts are stable. They compose — retrieve for knowledge, fine-tune for
  behaviour."

## Honesty notes

- Blue Peak Coffee Roasters is fictional; all facts are invented in
  `src/facts.py`. No real company data, no scraped text.
- v1 and v2 training + held-out evaluation both ran Dec 15, 2026 on a
  free Colab T4; real numbers in `results/report-v1.md` and
  `results/report-v2.md`. Keyword-match accuracy is a labelled proxy,
  not a human judgement.
- The adapter, once trained, will know 20 facts about a fake coffee company.
  The transferable skill is the pipeline and the measurement discipline.
