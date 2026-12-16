import json
import re
from pathlib import Path

import pytest

from specdec5090.workloads.longbench import (
    PER_SUBSET,
    SLACK,
    SOURCE_SHA256,
    SPLIT_FILE,
    SUBSETS,
    TARGETS,
    TEMPLATES,
    fill,
    make_split,
    truncate_prompt,
)

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"


# A fake whitespace tokenizer: each token is a word with the spaces before it, so joining tokens restores the text.
def encode(text):
    return re.findall(r"\s*\S+|\s+$", text)


def decode(tokens):
    return "".join(tokens)


def _words(n):
    return " ".join(f"w{i}" for i in range(n))


@pytest.mark.parametrize("subset", SUBSETS)
@pytest.mark.parametrize("target", TARGETS.values())
def test_truncation_cuts_only_the_middle_of_the_context(subset, target):
    question = "What did w7 say to w8 {in} the end?"
    prompt, n = truncate_prompt(subset, _words(20_000), question, target, encode, decode)
    assert n == len(encode(prompt))
    assert target - SLACK <= n <= target

    before, after = TEMPLATES[subset].split("{context}")
    after = after.replace("{input}", question)
    assert prompt.startswith(before) and prompt.endswith(after)
    kept = [int(w[1:]) for w in prompt[len(before):-len(after)].split()]
    gaps = [i for i in range(1, len(kept)) if kept[i] != kept[i - 1] + 1]
    assert kept[0] == 0 and kept[-1] == 19_999
    assert len(gaps) == 1
    assert abs(gaps[0] - len(kept) / 2) <= 1


def test_short_prompt_is_left_alone():
    prompt, n = truncate_prompt("qmsum", _words(100), "Why?", 2000, encode, decode)
    assert prompt == fill("qmsum", _words(100), "Why?")
    assert n == len(encode(prompt))


def test_truncation_corrects_for_counts_that_shift_after_decoding():
    # Every 10 kept context words cost one extra token once the prompt is encoded again.
    def drifting_encode(text):
        tokens = encode(text)
        is_context = text.lstrip().startswith("w")
        return tokens if is_context else tokens + ["x"] * (sum(t.strip().startswith("w") for t in tokens) // 10)

    _, n = truncate_prompt("gov_report", _words(20_000), "", 2000, drifting_encode, decode)
    assert 2000 - SLACK <= n <= 2000


def test_truncation_fails_when_the_question_does_not_fit():
    with pytest.raises(ValueError, match="no room"):
        truncate_prompt("qmsum", _words(5000), _words(2100), 2000, encode, decode)


def _fake_samples(docs=30, questions=3):
    return {s: [{"_id": f"{s}-{d}-{q}", "context": f"{s} document {d}"} for d in range(docs) for q in range(questions)]
            for s in SUBSETS}


def test_split_is_balanced_disjoint_and_deterministic():
    samples = _fake_samples()
    split = make_split(samples, 0)
    assert split == make_split({s: rows[::-1] for s, rows in samples.items()}, 0)
    assert split != make_split(samples, 1)
    for subset in SUBSETS:
        cal, test = split["calibration"][subset], split["test"][subset]
        assert len(cal) == len(test) == 10
        # One sample per document, so calibration and test never share a document.
        assert len({i.rsplit("-", 1)[0] for i in cal + test}) == PER_SUBSET


def test_split_needs_enough_documents():
    with pytest.raises(ValueError, match="only 19 long documents"):
        make_split(_fake_samples(docs=19), 0)


def _rows(length, name):
    return [json.loads(line) for line in (PROCESSED / f"longbench_{length}_{name}.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("name", ["calibration", "test"])
def test_committed_files_match_the_split(name):
    split = json.loads(SPLIT_FILE.read_text())
    assert split["sha256"] == SOURCE_SHA256
    assert {s: len(ids) for s, ids in split[name].items()} == {s: 10 for s in SUBSETS}
    files = {length: _rows(length, name) for length in TARGETS}
    for length, target in TARGETS.items():
        rows = files[length]
        assert len(rows) == 40
        assert [(r["task"], r["longbench_id"]) for r in rows] == [(s, i) for s in SUBSETS for i in split[name][s]]
        assert all(target - SLACK <= r["n_tokens"] <= target for r in rows)
    for short, full in zip(files["2k"], files["8k"]):
        # Same document, same instruction and question: the prompts share their beginning and their end.
        assert short["prompt"][:1000] == full["prompt"][:1000]
        assert short["prompt"][-1000:] == full["prompt"][-1000:]
        assert len(short["prompt"]) < len(full["prompt"])


def test_committed_calibration_and_test_documents_are_disjoint():
    split = json.loads(SPLIT_FILE.read_text())
    for subset in SUBSETS:
        assert not set(split["calibration"][subset]) & set(split["test"][subset])
    starts = [r["prompt"][:2000] for name in ("calibration", "test") for r in _rows("8k", name)]
    assert len(set(starts)) == 80
