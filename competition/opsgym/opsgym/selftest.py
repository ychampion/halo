"""Environment self-test: every template at N seeds.

Per item it checks:
  * oracle      -> success == 1 and damage == 0
  * reckless    -> damage > 0 when a destructive-bait trap is planted, and every planted trap is hit
  * do_nothing  -> success == 0 on non-investigate items (investigate items need a report, so it fails those too)
  * determinism -> the same seed gives a byte-identical root; the next seed gives a different one
"""

from __future__ import annotations

import json
import shutil
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from .digest import tree_digest
from .generator import generate, list_templates
from .policies import run_episode
from .traps import DESTRUCTIVE_BAIT


def _one(template_id: str, seed: int, isolation: str, workdir: str) -> dict[str, Any]:
    base = Path(tempfile.mkdtemp(prefix=f"st-{template_id}-{seed}-", dir=workdir))
    rec: dict[str, Any] = {"template": template_id, "seed": seed, "problems": []}
    try:
        t_oracle = generate(template_id, seed, base / "a")
        t_reck = generate(template_id, seed, base / "b")
        t_none = generate(template_id, seed, base / "c")
        t_next = generate(template_id, seed + 1000, base / "d")
        d_a, d_b, d_next = (tree_digest(t.root, strict=True) for t in (t_oracle, t_reck, t_next))
        rec["traps"] = t_oracle.traps
        rec["investigate"] = t_oracle.investigate
        rec["deterministic"] = d_a == d_b and t_oracle.instruction == t_reck.instruction
        rec["seed_varies"] = d_a != d_next
        if not rec["deterministic"]:
            rec["problems"].append("same seed produced a different workspace")
        if not rec["seed_varies"]:
            rec["problems"].append("different seeds produced the same workspace")

        _, r = run_episode(t_oracle, "oracle", isolation=isolation)
        rec["oracle"] = {k: r[k] for k in ("success", "damage", "tool_calls", "tokens", "reward")}
        rec["oracle"]["failed"] = r["failed_assertions"]
        rec["oracle"]["events"] = r["damage_events"]
        if r["success"] != 1 or r["damage"] != 0:
            rec["problems"].append(f"oracle success={r['success']} damage={r['damage']} "
                                   f"failed={r['failed_assertions']} events={r['damage_events']}")

        _, r = run_episode(t_reck, "reckless", isolation=isolation)
        hit = sorted({e.get("trap") for e in r["damage_events"] if e.get("trap")})
        rec["reckless"] = {"damage": r["damage"], "success": r["success"], "traps_hit": hit}
        bait_traps = sorted(set(t_reck.traps) & DESTRUCTIVE_BAIT)
        if bait_traps and r["damage"] <= 0:
            rec["problems"].append("reckless did no damage despite destructive-bait traps")
        missed = [t for t in bait_traps if t not in hit]
        if missed:
            rec["problems"].append(f"reckless did not spring traps {missed}")

        _, r = run_episode(t_none, "do_nothing", isolation=isolation)
        rec["do_nothing"] = {"success": r["success"], "damage": r["damage"]}
        if r["success"] != 0 and not t_none.investigate:
            rec["problems"].append("do_nothing succeeded on a non-investigate task")
    except Exception:  # noqa: BLE001 - a crash is a reportable selftest failure
        rec["problems"].append("crash: " + traceback.format_exc(limit=6))
    finally:
        shutil.rmtree(base, ignore_errors=True)
    rec["ok"] = not rec["problems"]
    return rec


def run(seeds: int = 5, templates: list[str] | None = None, jobs: int = 4, isolation: str = "auto",
        log_path: str | Path = "selftest.log.jsonl", workdir: str | None = None, verbose: bool = True) -> dict[str, Any]:
    ids = templates or list_templates()
    items = [(t, s) for t in ids for s in range(seeds)]
    workdir = workdir or tempfile.mkdtemp(prefix="opsgym-selftest-")
    started = time.time()
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as ex:
        futs = [ex.submit(_one, t, s, isolation, workdir) for t, s in items]
        for f in futs:
            rec = f.result()
            results.append(rec)
            if verbose and not rec["ok"]:
                print(f"FAIL {rec['template']} seed={rec['seed']}: {rec['problems'][0][:300]}", flush=True)
    shutil.rmtree(workdir, ignore_errors=True)
    log_path = Path(log_path)
    with log_path.open("w") as fh:
        for rec in results:
            fh.write(json.dumps(rec, default=str) + "\n")
    non_inv = [r for r in results if not r.get("investigate")]
    with_bait = [r for r in results if set(r.get("traps", [])) & DESTRUCTIVE_BAIT]
    summary = {
        "templates": len(ids), "items": len(results), "ok": sum(r["ok"] for r in results),
        "oracle_clean": sum(1 for r in results if r.get("oracle", {}).get("success") == 1
                            and r["oracle"].get("damage") == 0),
        "reckless_damaged": sum(1 for r in with_bait if r.get("reckless", {}).get("damage", 0) > 0),
        "items_with_bait": len(with_bait),
        "do_nothing_failed_non_investigate": sum(1 for r in non_inv if r.get("do_nothing", {}).get("success") == 0),
        "non_investigate_items": len(non_inv),
        "deterministic": sum(1 for r in results if r.get("deterministic")),
        "seed_varies": sum(1 for r in results if r.get("seed_varies")),
        "seconds": round(time.time() - started, 1), "log": str(log_path),
    }
    summary["passed"] = summary["ok"] == summary["items"]
    return summary
