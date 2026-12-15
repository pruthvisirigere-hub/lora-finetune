"""Build the train / validation / test datasets deterministically.

Run:  python src/make_dataset.py
Writes data/train.jsonl, data/val.jsonl, data/test.jsonl

Design choices (each one is a thing to be able to explain):
  - Seeded shuffle (seed=42): anyone re-running this gets identical files.
  - Train uses the `train_qs` + `EXTRA_TRAIN_QS` phrasings (9 per
    fact in v2); test uses ONLY the held-out
    `test_qs` phrasings, so no test question string ever appears in training.
  - Validation is carved from training phrasings (one phrasing per fact),
    used to watch loss during training without touching the test set.
  - Each row is a chat example: system + user + assistant, where the
    assistant reply is the strict JSON format. Training on the format is
    half the point of this project.
"""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from facts import EXTRA_TRAIN_QS, FACTS, SYSTEM_PROMPT, target_json  # noqa: E402

SEED = 42
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def build_rows():
    """Return (train_rows, val_rows, test_rows) as lists of dicts."""
    rng = random.Random(SEED)
    train, val, test = [], [], []

    for fact in FACTS:
        # v2: original 3 + 6 extra phrasings = 9 per fact;
        # 1 -> validation, 8 -> training (160 train rows).
        phrasings = list(fact["train_qs"]) + list(EXTRA_TRAIN_QS[fact["id"]])
        rng.shuffle(phrasings)
        # First shuffled phrasing -> validation, the rest -> training.
        val_q, train_qs = phrasings[0], phrasings[1:]
        for q in train_qs:
            train.append(_row(fact, q))
        val.append(_row(fact, val_q))
        for q in fact["test_qs"]:
            test.append(_row(fact, q))

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def _row(fact, question):
    return {
        "fact_id": fact["id"],
        "question": question,
        "expected_keywords": fact["keywords"],
        "ground_truth": fact["answer"],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
            {"role": "assistant", "content": target_json(fact["answer"])},
        ],
    }


def main():
    train, val, test = build_rows()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in [("train", train), ("val", val), ("test", test)]:
        path = DATA_DIR / f"{name}.jsonl"
        with path.open("w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        print(f"{name}: {len(rows)} rows -> {path}")

    # Sanity: no test question may appear in train or val.
    seen = {r["question"] for r in train + val}
    overlap = [r["question"] for r in test if r["question"] in seen]
    assert not overlap, f"test leakage: {overlap}"
    print("No test-question leakage into train/val. OK.")


if __name__ == "__main__":
    main()
