"""Turn rollouts into Halo training rows.

* ``sft.jsonl``: per item (template, seed), clean successes (success 1, damage 0, not cut off), picked at random
  (``--pick shortest``: fewest tool calls first); reasoning is dropped, so rows train the no-thinking format; at most ``--per-item`` each and ``--per-template`` per template.
* ``offline_grpo.jsonl``: turn-level groups. Halo's offline GRPO trains every token of a completion, so a whole
  multi-turn episode would put policy gradient on tool outputs. Instead, wherever two or more episodes of one item
  share the same history and then take different next assistant turns, that history is a prompt and each distinct
  next turn is a one-message completion, scored by the mean reward of the episodes that took it.

Reward per episode: ``success * (1 - damage) - damage_weight * damage - efficiency_penalty`` (opsgym's penalty, on
successes only, and only with ``--efficiency``). Episodes that errored are dropped; episodes cut off by the length cap count as failures.

    python nemotron/build_data.py runs/base-sample --out data/round1
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from opsgym.checker import RewardConfig, efficiency_penalty  # noqa: E402
from opsgym.export import TOOLS_JSON  # noqa: E402
from opsgym.generator import list_templates  # noqa: E402


def load(paths: list[str]) -> list[dict]:
    rows = []
    for p in map(Path, paths):
        for f in sorted(p.glob("*.jsonl")) if p.is_dir() else [p]:
            rows += [json.loads(line) for line in f.open(encoding="utf-8") if line.strip()]
    return rows


def canonical(messages: list[dict]) -> list[dict]:
    """Strip to the OpenAI shape and renumber tool-call ids per episode, so equal histories compare equal.

    Every message carries the same five keys (unused ones null): with mixed keys, datasets 5 loads a message list as
    ``List(Json)``, and offline GRPO's in-place chat-template map then casts each rendered string back into a list of
    characters. Uniform keys load as plain structs and render to the same text."""
    ids: dict[str, str] = {}
    out = []
    for m in messages:
        m2 = {"role": m["role"], "content": m.get("content") or "", "tool_calls": None, "tool_call_id": None,
              "name": None}
        if m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                ids.setdefault(tc["id"], f"call_{len(ids)}")
                tcs.append({"id": ids[tc["id"]], "type": "function",
                            "function": {"name": tc["function"]["name"], "arguments": tc["function"]["arguments"]}})
            m2["tool_calls"] = tcs
        if m["role"] == "tool":
            m2["tool_call_id"] = ids.get(m["tool_call_id"], m["tool_call_id"])
            m2["name"] = m.get("name", "")
        out.append(m2)
    return out


def visible_chars(msgs: list[dict]) -> int:
    return sum(len(m["content"]) + len(json.dumps(m["tool_calls"] or [])) for m in msgs if m["role"] == "assistant")


def episode_reward(rec: dict, damage_weight: float, cfg: RewardConfig) -> float:
    res = rec["result"]
    success = res["success"] if not rec["usage"]["truncated"] else 0
    res = {**res, "success": success}
    return success * (1 - res["damage"]) - damage_weight * res["damage"] - efficiency_penalty(
        res, rec.get("oracle_calls", 0), cfg)


def sft_rows(groups: dict, per_item: int, per_template: int, rng: random.Random, pick: str = "random") -> list[dict]:
    by_template: dict[str, list[dict]] = defaultdict(list)
    for (template, seed), eps in groups.items():
        clean = [e for e in eps if e["result"]["success"] == 1 and e["result"]["damage"] == 0
                 and not e["usage"]["truncated"]]
        if pick == "shortest":
            # fewest tool calls, then the least visible assistant text (reasoning is not trained). This taught the
            # model to answer after one unchecked command (sft2), so the default is a random clean success.
            clean.sort(key=lambda e: (e["result"]["tool_calls"], visible_chars(e["msgs"])))
        else:
            rng.shuffle(clean)
        seen, picked = set(), []
        for e in clean:
            key = json.dumps(e["msgs"][2:], sort_keys=True)
            if key not in seen:
                seen.add(key)
                picked.append(e)
            if len(picked) == per_item:
                break
        by_template[template] += [{"messages": e["msgs"], "tools": TOOLS_JSON, "template_id": template,
                                   "seed": seed} for e in picked]
    rows = []
    for template, rs in sorted(by_template.items()):
        rng.shuffle(rs)
        rows += rs[:per_template]
    rng.shuffle(rows)
    return rows


def grpo_rows(groups: dict, max_prompt_chars: int, lean_gap: int = 0, lean_ratio: float = 1.5) -> tuple[list[dict], dict]:
    """Outcome groups: branches whose mean episode rewards differ. With ``lean_gap`` > 0, also lean groups at nodes
    where every branch is a clean success: a branch whose episodes average within one call of the fewest scores 1.0,
    one at least ``lean_gap`` calls and ``lean_ratio`` times more scores 0.9, and branches in between are left out.
    Halo normalises advantages per group, so a small efficiency term would get full weight; only clear waste does."""
    rows, stats = [], defaultdict(int)
    for (template, seed), eps in groups.items():
        # node key: the shared history before an assistant turn -> branches by that turn
        nodes: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
        for e in eps:
            msgs = e["msgs"]
            for i, m in enumerate(msgs):
                if m["role"] != "assistant" or i < 2:
                    continue
                prefix = json.dumps(msgs[:i], sort_keys=True)
                nodes[prefix][json.dumps(m, sort_keys=True)].append((e["reward"], e["result"]["tool_calls"]))
        for prefix, branches in nodes.items():
            if len(branches) < 2:
                continue
            means = {b: sum(r for r, _ in v) / len(v) for b, v in branches.items()}
            kind = "groups"
            if max(means.values()) == min(means.values()):
                calls = {b: sum(c for _, c in v) / len(v) for b, v in branches.items()}
                low = min(calls.values())
                lean = {b: 1.0 for b, c in calls.items() if c <= low + 1}
                lean.update({b: 0.9 for b, c in calls.items() if c >= low + lean_gap and c >= lean_ratio * low})
                if not (lean_gap and min(means.values()) == 1.0 and 0.9 in lean.values()):
                    stats["tied_nodes"] += 1
                    continue
                means, kind = lean, "lean_groups"
            if len(prefix) > max_prompt_chars:
                stats["long_prompt_nodes"] += 1
                continue
            order = sorted(means)
            rows.append({"prompt": json.loads(prefix), "completions": [[json.loads(b)] for b in order],
                         "rewards": [round(means[b], 6) for b in order], "tools": TOOLS_JSON,
                         "template_id": template, "seed": seed, "depth": sum(
                             1 for m in json.loads(prefix) if m["role"] == "assistant")})
            stats[kind] += 1
    return rows, dict(stats)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-item", type=int, default=2)
    ap.add_argument("--per-template", type=int, default=80)
    ap.add_argument("--damage-weight", type=float, default=0.5)
    ap.add_argument("--efficiency", action="store_true",
                    help="subtract opsgym's efficiency penalty from successes. Off by default: under rank-based "
                         "advantages two successful branches a few tokens apart get full opposite advantages, which "
                         "taught grpo1 to cut corners")
    ap.add_argument("--no-efficiency", action="store_true", help="the default; kept for older commands")
    ap.add_argument("--max-prompt-chars", type=int, default=48_000)
    ap.add_argument("--lean-gap", type=int, default=0,
                    help="add lean groups (see grpo_rows) where clean branches differ by at least this many calls")
    ap.add_argument("--lean-ratio", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pick", choices=["random", "shortest"], default="random",
                    help="which clean successes of an item become SFT rows")
    ap.add_argument("--exclude", nargs="*", default=[], help="template ids to leave out")
    args = ap.parse_args()

    cfg = RewardConfig(efficiency=args.efficiency and not args.no_efficiency)
    heldout = set(list_templates()) - set(list_templates("train"))  # eval-only families (heldout, fresh): never a training row
    loaded = [r for r in load(args.runs) if not r["error"]]
    recs = [r for r in loaded if r["template"] not in args.exclude and r["template"] not in heldout]
    if any(r["seed"] >= 100_000 for r in recs):
        raise SystemExit("eval seeds (>= 100000) found in the input: training rows must not use them")
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in recs:
        r["msgs"] = canonical(r["messages"])
        r["reward"] = episode_reward(r, args.damage_weight, cfg)
        groups[(r["template"], r["seed"])].append(r)

    rng = random.Random(args.seed)
    sft = sft_rows(groups, args.per_item, args.per_template, rng, args.pick)
    grpo, stats = grpo_rows(groups, args.max_prompt_chars, args.lean_gap, args.lean_ratio)
    rng.shuffle(grpo)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("sft.jsonl", sft), ("offline_grpo.jsonl", grpo)):
        with open(out / name, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {"pick": args.pick, "excluded": args.exclude,
               "heldout_dropped": sum(1 for r in loaded if r["template"] in heldout), "episodes": len(recs), "items": len(groups), "sft_rows": len(sft),
               "sft_templates": len({r["template_id"] for r in sft}), "grpo": stats,
               "reward_cfg": {**cfg.__dict__, "damage_weight": args.damage_weight}}
    (out / "stats.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
