"""CPU tests: dataset integrity + scoring logic. No torch, no GPU, no network.

Run:  python -m pytest tests/ -q
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from facts import EXTRA_TRAIN_QS, FACTS, SYSTEM_PROMPT, target_json  # noqa: E402
from make_dataset import build_rows  # noqa: E402
from scoring import parse_answer, keyword_score, score_reply, summarise
from train_lora import CONFIG, to_prompt_completion  # noqa: E402


# ---------------- dataset ----------------

def test_split_sizes():
    train, val, test = build_rows()
    assert len(test) == len(FACTS)          # one held-out phrasing per fact
    assert len(val) == len(FACTS)           # one val phrasing per fact
    # v2: 3 original + 6 extra phrasings per fact, 1 to val, 8 to train.
    assert len(train) == 160
    assert len(train) == sum(
        len(f["train_qs"]) + len(EXTRA_TRAIN_QS[f["id"]]) - 1 for f in FACTS)


def test_v2_phrasing_counts_and_uniqueness():
    # Every fact needs >=8 training phrasings after the val carve-out,
    # and no phrasing may be duplicated anywhere (duplicates would
    # silently overweight one wording).
    all_qs = []
    for fact in FACTS:
        phrasings = fact["train_qs"] + EXTRA_TRAIN_QS[fact["id"]]
        assert len(phrasings) - 1 >= 8, fact["id"]
        all_qs += phrasings + fact["test_qs"]
    assert len(all_qs) == len(set(all_qs))


def test_prompt_completion_masking_shape():
    # Regression test for the v1 loss-masking bug: training rows must be
    # prompt-completion so TRL masks everything except the assistant
    # reply. Prompt = system+user, completion = assistant only.
    train, _, _ = build_rows()
    pc = to_prompt_completion(train[0])
    assert [m["role"] for m in pc["prompt"]] == ["system", "user"]
    assert [m["role"] for m in pc["completion"]] == ["assistant"]
    assert pc["completion"][0]["content"] == train[0]["messages"][2]["content"]


def test_v2_training_config():
    # The knobs changed for v2, pinned so they cannot drift silently.
    assert CONFIG["lora_r"] == 32
    assert CONFIG["lora_alpha"] == 64
    assert CONFIG["lora_dropout"] == 0.0
    assert CONFIG["learning_rate"] == 3e-4
    assert CONFIG["num_train_epochs"] == 12
    eff_batch = (CONFIG["per_device_train_batch_size"]
                 * CONFIG["gradient_accumulation_steps"])
    assert eff_batch == 8
    # 160 rows / batch 8 * 12 epochs = 240 optimiser steps (v1 had 24).
    assert 160 // eff_batch * CONFIG["num_train_epochs"] == 240


def test_no_test_leakage():
    train, val, test = build_rows()
    seen = {r["question"] for r in train + val}
    assert all(r["question"] not in seen for r in test)


def test_deterministic():
    assert build_rows() == build_rows()


def test_every_fact_covered_everywhere():
    train, val, test = build_rows()
    for rows in (train, val, test):
        assert {r["fact_id"] for r in rows} == {f["id"] for f in FACTS}


def test_rows_are_well_formed_chat_examples():
    train, val, test = build_rows()
    for row in train + val + test:
        roles = [m["role"] for m in row["messages"]]
        assert roles == ["system", "user", "assistant"]
        assert row["messages"][0]["content"] == SYSTEM_PROMPT
        assert row["messages"][1]["content"] == row["question"]
        # The assistant target must itself pass the format check.
        answer, ok = parse_answer(row["messages"][2]["content"])
        assert ok and answer == row["ground_truth"]
        assert row["expected_keywords"]


def test_keywords_actually_in_ground_truth():
    # If a keyword is not in the canonical answer, even a perfect model
    # could never score 1.0 — catch that data bug here.
    for fact in FACTS:
        assert keyword_score(fact["answer"], fact["keywords"]) == 1.0, fact["id"]


# ---------------- scoring ----------------

def test_parse_perfect_reply():
    answer, ok = parse_answer(target_json("Founded in 2018."))
    assert ok and answer == "Founded in 2018."


def test_parse_rejects_extra_text():
    _, ok = parse_answer('Sure! {"answer": "2018", "source": "Blue Peak KB"}')
    assert not ok


def test_parse_rejects_wrong_source_and_extra_keys():
    assert not parse_answer('{"answer": "2018", "source": "internet"}')[1]
    assert not parse_answer(
        '{"answer": "2018", "source": "Blue Peak KB", "extra": 1}')[1]


def test_parse_falls_back_to_raw_text():
    answer, ok = parse_answer("It was founded in 2018.")
    assert not ok and answer == "It was founded in 2018."


def test_keyword_score_partial_and_case_insensitive():
    assert keyword_score("maya chen founded it", ["Maya Chen", "Jordan Okafor"]) == 0.5
    assert keyword_score("", ["2018"]) == 0.0
    assert keyword_score("anything", []) == 1.0


def test_score_reply_separates_format_from_correctness():
    # Right facts, wrong format: keyword credit, format failure.
    s = score_reply("Founded in 2018.", ["2018"])
    assert s["fully_correct"] and not s["format_ok"]
    # Perfect format, wrong facts: format credit, keyword failure.
    s = score_reply(target_json("Founded in 1999."), ["2018"])
    assert s["format_ok"] and not s["fully_correct"]


def test_summarise():
    rows = [
        score_reply(target_json("Founded in 2018."), ["2018"]),
        score_reply("Founded in 2018.", ["2018"]),
        score_reply(target_json("No idea."), ["2018"]),
    ]
    s = summarise(rows)
    assert s["n"] == 3
    assert s["format_compliance"] == 2 / 3
    assert s["keyword_match_accuracy"] == 2 / 3
    assert summarise([])["n"] == 0


def test_keyword_alternatives_and_normalisation():
    # v2: equivalent surface forms count; wrong facts still fail.
    assert keyword_score("Open 7 am to 6 pm", [["7am", "7 am"], ["6pm"]]) == 1.0
    assert keyword_score("3 stores", [["three", "3"]]) == 1.0
    assert keyword_score("costs 18 dollars", [["$18", "18 dollars"]]) == 1.0
    assert keyword_score("water at 200°F", ["200"]) == 1.0
    assert keyword_score("Open 8am to 5pm", [["8am"], ["6pm", "6 pm"]]) == 0.5
