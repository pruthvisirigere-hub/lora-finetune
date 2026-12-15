# STUDY.md — learn this project stage by stage

How to use this: do one stage at a time. Read the piece, run what it says,
then answer the **explain-back** questions out loud in your own words (to
Jessie, or to yourself). Then the **quiz**. A stage counts as learned when
you can explain it technically *and* say how the code does it. Picture first,
details second — the README is the picture; this file is the walk.

---

## Stage 1 — What fine-tuning and LoRA actually are

Read: README "The whole picture first", then the header comment of
`src/train_lora.py`.

Key ideas: weights = the model's numbers. Full fine-tuning updates all of
them. LoRA freezes them and trains small adapter matrices ("sticky notes").
Rank = size of each note. Alpha/r = how strongly notes are applied.

**Explain back:**
1. In the book analogy, what is the book, what are the sticky notes, and
   what does "peeling them off" correspond to in code?
2. Why does training only ~1.2% of parameters make a free GPU enough?
3. When would you choose full fine-tuning over LoRA? When RAG over both?

**Quiz:**
1. Rank 16 → rank 64: what improves, what gets riskier on a tiny dataset?
2. True or false: after LoRA training, the base model's weights have changed.
3. The adapter file is a few tens of MB while the base model is ~3GB. Why?

## Stage 2 — Dataset design (the part most people skip)

Read: `src/facts.py`, `src/make_dataset.py`. Run:
`python src/make_dataset.py` and open one line of each JSONL file.

Key ideas: train/val/test have different jobs. Test phrasings are held out so
you measure learning, not memorisation. Seeded shuffle = reproducible.
The assistant target *is* the strict JSON — format is trained, not hoped for.

**Explain back:**
1. Why is testing on the exact training questions a dishonest measurement?
2. What is the validation set for, and why must it not be the test set?
3. Why does every row include the same system prompt?

**Quiz:**
1. A test question accidentally appears in training. Which test in
   `tests/` catches it, and how?
2. Seed 42 → seed 7: what changes, what must not change?
3. Why 20 facts × several phrasings instead of 80 unrelated facts?

## Stage 3 — Scoring before training (measure first)

Read: `src/scoring.py`. Run: `python -m pytest tests/ -q`.

Key ideas: format compliance and keyword accuracy are separate scores. A
right answer in the wrong format fails format but keeps keyword credit.
Keyword match is a labelled proxy, not truth.

**Explain back:**
1. Why never merge format + correctness into one "accuracy" number?
2. What can keyword matching *not* detect? Give an example answer that
   scores 1.0 but is actually wrong.
3. Why write the scorer and its tests before training anything?

**Quiz:**
1. Reply: `Sure! {"answer": "2018", "source": "Blue Peak KB"}` — format
   pass or fail? Why is that the right call for a real product?
2. Reply has perfect JSON but the wrong year. Which score moves?

## Stage 4 — Training run (Colab)

Read: the CONFIG comments in `src/train_lora.py` — every knob. Then run
`notebooks/lora_colab.ipynb` on Colab with a T4 GPU (README has the clicks).

Watch for: `print_trainable_parameters` output (v1: 1.1820%; v2 rank 32: roughly double), training
loss going down, validation loss per epoch.

**Explain back:**
1. What does the loss number mean, in plain words? What should its curve
   look like, and what does it mean if val loss starts rising while train
   loss keeps falling?
2. Why is the LoRA learning rate (v2: 3e-4) so much higher than full
   fine-tuning rates?
3. What do gradient accumulation and fp16 each buy you? Why fp16 and
   not bf16 on a free T4?

**Quiz:**
1. Effective batch size with batch 4 and accumulation 2? How many
   optimiser steps is 160 rows x 12 epochs at that batch size?
2. v1's eval token accuracy hit 90.5% while held-out facts stayed 0%.
   Explain how both can be true. (Hint: which tokens dominate the loss
   when nothing is masked?)
3. Why `do_sample=False` matters in evaluation but not in training.

## Stage 5 — Before/after evaluation and honest reporting

Read: `src/evaluate.py`, `results/report-v1.md` (v1: format 100%,
keyword accuracy 0% -> 0%) and `results/report-v2.md` (v2, run
Dec 15, 2026: format 100% -> 100%, keyword accuracy 0% -> 70%
(14/20), mean keyword score 0.13 -> 0.77, same 20 held-out questions).

Key ideas: identical held-out questions, greedy decoding, before vs after.
Report whatever the numbers are. Diagnose misses from the per-question
detail instead of hiding them.

**Explain back:**
1. Why must before and after use the *same* questions and greedy decoding?
2. Pick one missed question from your report: was it a format miss, a fact
   miss, or a phrasing the model didn't generalise to? How can you tell?
3. v2 changed phrasings/fact, loss masking, rank, lr, epochs, and
   batch size together. What is the downside of changing everything
   at once, and what would a cleaner experiment look like?

**Quiz:**
1. After: format 100%, keyword accuracy 60%. Before: format 40%, keyword
   5%. What did LoRA clearly teach, and what is still weak?
2. A classmate reports "95% accuracy" from training questions. What's wrong
   with that claim, in one sentence?

## Stage 6 — Say it in an interview

Read: README "Interview say-it lines" — real numbers are filled in (v2: 70% keyword-match, 14/20, format 100%).

**Explain back (the final exam):** Give the 60-second version: problem →
why LoRA → dataset design → training config → measured result → limitation →
next step. Then answer these follow-ups cold:
1. "Why not just prompt the model with the facts?" (→ format reliability,
   prompt cost every call, facts stable; but prompting/RAG wins when facts
   change often — say both sides.)
2. "How would this scale to 10,000 facts?" (→ dataset generation, higher
   rank/epochs, dedup, contamination checks, eval set growth, judge model.)
3. "How do you know it didn't just memorise?" (→ held-out phrasings +
   leakage test; and its limit: same facts, new wordings only.)


## Stage 7 — The v1 failure and v2 fix, as an interview story

Read: README "v1 result and diagnosis", `results/report-v1.md`, and
`results/report-v2.md`. v2 outcome: keyword-match accuracy 0% -> 70%
(14/20), mean keyword score 0.13 -> 0.77, format 100% throughout.
The 6 misses are mostly fact-confusion between similar facts
(founders vs market-stall origin, signature blend vs darkest roast).

Key ideas: a great-looking training log can hide a failed model.
Token accuracy counts boilerplate; held-out fact accuracy does not.
LoRA = behaviour/format; RAG = facts. Changing one variable at a time
is cleaner science, but time is also a variable.

**Explain back:**
1. Tell the v1 story in 60 seconds: setup, misleading log, held-out
   result, diagnosis, v2 changes, lesson.
2. When would you fine-tune for facts anyway, knowing v1's result?
3. A product needs correct prices that change weekly and strict JSON.
   Design it: what does RAG do, what does LoRA do, what does neither do?

**Quiz:**
1. Which single v2 change mattered most, and how would you prove it
   (v2 changed masking, phrasings, rank, lr, epochs, batch together)?
2. v2 reached 70% but 6 misses remain, mostly fact-confusion. What do
   you conclude about memorising facts in weights, and what would you
   build instead for exact, changing facts?
