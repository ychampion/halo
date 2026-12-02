"""Check that eval items do not repeat training prompts: exact and near duplicates of the user instruction.

Compares the user instruction of every eval episode (``episodes.jsonl`` files written by ``opsgym.agent_eval``) with
every user message in the training rows (offline GRPO prompts), by exact match and by word-set Jaccard similarity.

    python nemotron/overlap_check.py data/round2-lean5/offline_grpo.jsonl runs/h9-base-s*/shard-000.jsonl
"""

from __future__ import annotations

import argparse
import json
import re


def words(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"[a-z0-9_./-]+", text.lower()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("train", help="offline_grpo.jsonl")
    ap.add_argument("episodes", nargs="+", help="eval episodes.jsonl files")
    args = ap.parse_args()

    train = set()
    for line in open(args.train, encoding="utf-8"):
        for m in json.loads(line)["prompt"]:
            if m["role"] == "user":
                train.add(m["content"])
    train_sets = [words(t) for t in train]

    instr = {}
    for path in args.episodes:
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            instr[(r["template"], r["seed"])] = next(m["content"] for m in r["messages"] if m["role"] == "user")
    exact = sum(1 for t in instr.values() if t in train)
    best = [max((len(w & s) / len(w | s) for s in train_sets), default=0.0) for w in map(words, instr.values())]
    out = {"eval_items": len(instr), "train_prompts": len(train), "exact_duplicates": exact,
           "max_jaccard": round(max(best), 3), "items_jaccard_ge_0.8": sum(b >= 0.8 for b in best),
           "items_jaccard_ge_0.5": sum(b >= 0.5 for b in best)}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
