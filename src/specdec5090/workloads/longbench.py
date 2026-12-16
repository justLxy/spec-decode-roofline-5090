"""LongBench prompts cut to about 2K and 8K tokens, with a fixed calibration/test split.

We use four long English subsets of LongBench v1: narrativeqa and hotpotqa (question answering), gov_report and
qmsum (summarization). Each sample is filled into its LongBench prompt template. We keep samples whose filled
prompt has at least 8,000 tokens, pick 20 per subset and split them 10 calibration / 10 test. The 2K and 8K files
hold the same samples in the same order, so only the length changes between them.

Several LongBench samples can ask about the same document (narrativeqa has 200 samples on 20 documents). We keep
one sample per document, so no document is in both calibration and test.

To shorten a prompt we cut the middle of the context and join what is left of the beginning and the end, as
LongBench does. The instruction and the question are never cut. `n_tokens` counts the prompt text alone, without
the chat template that `vllm bench serve` adds.

Usage (download SOURCE_URL to a path outside the repo first; without access to the gated Llama repo, add
`--tokenizer NousResearch/Meta-Llama-3.1-8B-Instruct`):
  pip install -e ".[data]"
  python -m specdec5090.workloads.longbench --data-zip ~/Downloads/longbench_data.zip --out-dir data/processed
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import zipfile
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path

SOURCE_REVISION = "5e628be450b7e67fb7ae6e201bd6d8f7056f7672"
SOURCE_URL = f"https://huggingface.co/datasets/zai-org/LongBench/resolve/{SOURCE_REVISION}/data.zip"
SOURCE_SHA256 = "cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64"
# Both revisions are the ones in configs/env.yaml. Their tokenizer.json files are identical (git blob 5cc5f00a), so
# either one gives the same output. The official repo is gated; the mirror is not.
TOKENIZER = "meta-llama/Llama-3.1-8B-Instruct"
TOKENIZER_REVISIONS = {
    TOKENIZER: "0e9e39f249a16976918f6564b8830bc894c89659",
    "NousResearch/Meta-Llama-3.1-8B-Instruct": "d10aef7999a2b5ba950ab3974312feeedbfe0b77",
}

# Copied verbatim (typos included) from LongBench/config/dataset2prompt.json in github.com/THUDM/LongBench
# at commit c5ea10bcd06285223c58dfed76bbc92d22273709.
TEMPLATES = {
    "narrativeqa": (
        "You are given a story, which can be either a novel or a movie script, and a question. Answer the question "
        "asconcisely as you can, using a single phrase if possible. Do not provide any explanation.\n\n"
        "Story: {context}\n\n"
        "Now, answer the question based on the story asconcisely as you can, using a single phrase if possible. "
        "Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:"),
    "hotpotqa": (
        "Answer the question based on the given passages. Only give me the answer and do not output any other "
        "words.\n\nThe following are given passages.\n{context}\n\n"
        "Answer the question based on the given passages. Only give me the answer and do not output any other "
        "words.\n\nQuestion: {input}\nAnswer:"),
    "gov_report": (
        "You are given a report by a government agency. Write a one-page summary of the report.\n\n"
        "Report:\n{context}\n\nNow, write a one-page summary of the report.\n\nSummary:"),
    "qmsum": (
        "You are given a meeting transcript and a query containing a question or instruction. Answer the query in "
        "one or more sentences.\n\nTranscript:\n{context}\n\n"
        "Now, answer the query based on the above meeting transcript in one or more sentences.\n\n"
        "Query: {input}\nAnswer:"),
}
SUBSETS = tuple(TEMPLATES)
TARGETS = {"2k": 2000, "8k": 8000}
SLACK = 50  # a prompt must land in [target - SLACK, target]
PER_SUBSET = 20
SPLIT_FILE = Path(__file__).resolve().parents[3] / "configs" / "splits" / "longbench_split.json"

Encode = Callable[[str], Sequence]
Decode = Callable[[Sequence], str]


def load_samples(path: Path) -> dict[str, list[dict]]:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError(f"unexpected LongBench file hash {digest}")
    with zipfile.ZipFile(path) as z:
        return {s: [json.loads(line) for line in z.read(f"data/{s}.jsonl").decode().splitlines() if line.strip()]
                for s in SUBSETS}


def fill(subset: str, context: str, question: str) -> str:
    return TEMPLATES[subset].format(context=context, input=question)


def truncate_prompt(subset: str, context: str, question: str, target: int, encode: Encode,
                    decode: Decode) -> tuple[str, int]:
    """Fill the template, cutting the middle of the context until the prompt has at most `target` tokens.

    Returns the prompt and its token count. Token counts can shift when the two halves are joined and encoded
    again, so we re-encode the whole prompt and adjust the context budget until the count is in range.
    """
    prompt = fill(subset, context, question)
    n = len(encode(prompt))
    if n <= target:
        return prompt, n
    ids = encode(context)
    budget = target - len(encode(fill(subset, "", question)))
    for _ in range(20):
        if budget < 2:
            raise ValueError(f"{subset}: no room for the context in {target} tokens")
        tail = budget // 2
        head = budget - tail
        # A cut inside a multi-byte character decodes to U+FFFD, so drop it at the seam.
        kept = decode(ids[:head]).rstrip("\ufffd") + decode(ids[len(ids) - tail:]).lstrip("\ufffd")
        prompt = fill(subset, kept, question)
        n = len(encode(prompt))
        if target - SLACK <= n <= target:
            return prompt, n
        budget += target - n
    raise ValueError(f"{subset}: could not reach {target} tokens (last count {n})")


def make_split(samples: dict[str, list[dict]], seed: int = 0,
               per_subset: int = PER_SUBSET) -> dict[str, dict[str, list[str]]]:
    """Pick `per_subset` documents per subset, one sample each, and split them in half."""
    split: dict[str, dict[str, list[str]]] = {"calibration": {}, "test": {}}
    for subset in sorted(samples):
        rng = random.Random(f"{seed}-{subset}")  # one generator per subset, so subsets don't affect each other
        by_doc: dict[str, list[str]] = defaultdict(list)
        for s in samples[subset]:
            by_doc[s["context"]].append(s["_id"])
        if len(by_doc) < per_subset:
            raise ValueError(f"{subset}: only {len(by_doc)} long documents, need {per_subset}")
        ids = [rng.choice(group) for group in sorted(sorted(g) for g in by_doc.values())]
        picked = rng.sample(ids, per_subset)
        half = per_subset // 2
        split["calibration"][subset] = sorted(picked[:half])
        split["test"][subset] = sorted(picked[half:])
    return split


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-zip", type=Path, required=True, help=f"local copy of {SOURCE_URL}")
    ap.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--tokenizer", choices=list(TOKENIZER_REVISIONS), default=TOKENIZER)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer, revision=TOKENIZER_REVISIONS[args.tokenizer])

    def encode(text: str) -> list[int]:
        return tok.encode(text, add_special_tokens=False)

    def decode(ids: Sequence[int]) -> str:
        return tok.decode(ids, clean_up_tokenization_spaces=False)

    min_tokens = max(TARGETS.values())
    long_samples: dict[str, list[dict]] = {}
    for subset, rows in load_samples(args.data_zip).items():
        long_samples[subset] = [r for r in rows if len(encode(fill(subset, r["context"], r["input"]))) >= min_tokens]
        print(f"{subset}: {len(long_samples[subset])} of {len(rows)} samples have at least {min_tokens} tokens, "
              f"from {len({r['context'] for r in long_samples[subset]})} documents")

    split = make_split(long_samples, args.seed)
    SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_FILE.write_text(json.dumps({"source": SOURCE_URL, "sha256": SOURCE_SHA256, "tokenizer": TOKENIZER,
                                      "tokenizer_revision": TOKENIZER_REVISIONS[TOKENIZER], "seed": args.seed,
                                      "min_tokens": min_tokens, **split}, indent=1) + "\n")

    by_id = {(subset, r["_id"]): r for subset, rows in long_samples.items() for r in rows}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for length, target in TARGETS.items():
        for name, ids in split.items():
            path = args.out_dir / f"longbench_{length}_{name}.jsonl"
            counts = []
            with open(path, "w") as f:
                for subset, sid in ((s, i) for s in SUBSETS for i in ids[s]):
                    r = by_id[subset, sid]
                    prompt, n = truncate_prompt(subset, r["context"], r["input"], target, encode, decode)
                    if not target - SLACK <= n <= target:
                        raise ValueError(f"{subset} {sid}: {n} tokens is outside [{target - SLACK}, {target}]")
                    f.write(json.dumps({"prompt": prompt, "longbench_id": sid, "task": subset, "n_tokens": n}) + "\n")
                    counts.append(n)
            print(f"{path.name}: {len(counts)} prompts, n_tokens mean {sum(counts) / len(counts):.1f}, "
                  f"range {min(counts)} to {max(counts)}")


if __name__ == "__main__":
    main()
