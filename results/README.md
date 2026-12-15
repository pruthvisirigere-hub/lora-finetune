# Results

- `report-v1.md` — the real v1 run (Dec 15, 2026, Colab T4): format
  100% -> 100%, keyword-match accuracy 0% -> 0%, mean keyword score
  0.08 -> 0.12, with diagnosis. These are measured numbers.
- `report-v2.md` — the real v2 run (Dec 15, 2026, Colab T4): format
  100% -> 100%, keyword-match accuracy 0% -> 70% (14/20), mean
  keyword score 0.13 -> 0.77, per-question detail and miss analysis.
- `report.md` / `results.json` — written by `src/evaluate.py` on each
  run (the v2 copies live in the Colab session that produced
  `report-v2.md`). The evaluate script refuses to run without a
  trained adapter so placeholder numbers can never sneak in.
