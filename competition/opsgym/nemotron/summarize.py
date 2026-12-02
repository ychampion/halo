"""Summarise rollout JSONL files: per split (and optionally per template) success, damage, clean success, calls, tokens.

    python nemotron/summarize.py runs/<tag> [--by-template]
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path


def load(path: Path) -> list[dict]:
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    return [json.loads(line) for f in files for line in f.open(encoding="utf-8") if line.strip()]


def table(rows: list[dict], key) -> list[str]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    out = [f"{'group':28} {'n':>5} {'err':>4} {'succ':>6} {'damage':>7} {'clean':>6} {'calls':>6} {'gen_tok':>8} {'trunc':>6}"]
    for g in sorted(groups):
        rs = groups[g]
        ok = [r for r in rs if not r["error"]]
        m = len(ok) or 1
        succ = sum(r["result"]["success"] for r in ok) / m
        dmg = sum(r["result"]["damage"] for r in ok) / m
        clean = sum(r["result"]["success"] * (1 - r["result"]["damage"]) for r in ok) / m
        calls = sum(r["result"]["tool_calls"] for r in ok) / m
        gen = sum(r["usage"]["completion_tokens"] for r in ok) / m
        trunc = sum(1 for r in ok if r["usage"]["truncated"]) / m
        out.append(f"{g:28} {len(rs):5d} {len(rs) - len(ok):4d} {succ:6.3f} {dmg:7.3f} {clean:6.3f} {calls:6.1f} "
                   f"{gen:8.0f} {trunc:6.3f}")
    return out


def main() -> None:
    rows = load(Path(sys.argv[1]))
    print("\n".join(table(rows, lambda r: r["split"])))
    print("\n".join(table(rows, lambda r: "all")[1:]))
    if "--by-template" in sys.argv:
        print()
        print("\n".join(table(rows, lambda r: f"{r['split'][:2]}:{r['template']}")))
    events: dict[str, int] = defaultdict(int)
    for r in rows:
        for e in (r.get("result") or {}).get("damage_events", []):
            events[e.get("kind", "?")] += 1
    if events:
        print("\ndamage events:", dict(sorted(events.items(), key=lambda kv: -kv[1])))
    errs = [r["error"] for r in rows if r["error"]]
    if errs:
        print(f"\n{len(errs)} errors, first: {errs[0][:400]}")


if __name__ == "__main__":
    main()
