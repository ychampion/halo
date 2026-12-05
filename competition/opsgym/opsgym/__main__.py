"""CLI: ``python -m opsgym {list,gen,run,selftest,export,prompts}``."""

from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="opsgym", description="Seeded ops tasks with traps, a tool runner and a checker.")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("list", help="list templates")
    s.add_argument("--split", choices=["train", "heldout", "fresh", "real"])
    s.add_argument("--family")

    s = sub.add_parser("gen", help="generate one task into DIR (DIR/root + DIR/task.json)")
    s.add_argument("--template", required=True)
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--show-spec", action="store_true", help="print the hidden spec too")

    s = sub.add_parser("run", help="generate a task and run a reference policy on it")
    s.add_argument("--template", required=True)
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--policy", default="oracle", choices=["oracle", "reckless", "do_nothing"])
    s.add_argument("--isolation", default="auto", choices=["auto", "bwrap", "netns", "none"])
    s.add_argument("--transcript", action="store_true", help="print the transcript messages")

    s = sub.add_parser("selftest", help="every template x N seeds: oracle/reckless/do_nothing/determinism")
    s.add_argument("--seeds", type=int, default=5)
    s.add_argument("--jobs", type=int, default=4)
    s.add_argument("--template", action="append", help="limit to these templates (repeatable)")
    s.add_argument("--isolation", default="auto", choices=["auto", "bwrap", "netns", "none"])
    s.add_argument("--log", default="selftest.log.jsonl")

    s = sub.add_parser("export", help="run reference policies and write offline-GRPO and SFT jsonl")
    s.add_argument("--out", required=True, help="output directory")
    s.add_argument("--seeds", type=int, default=2)
    s.add_argument("--split", choices=["train", "heldout", "fresh", "real"], default="train")
    s.add_argument("--template", action="append")
    s.add_argument("--policies", default="oracle,reckless,do_nothing",
                   help="comma list; the GRPO group per item holds one completion per policy")
    s.add_argument("--args-format", choices=["object", "json"], default="json")
    s.add_argument("--isolation", default="auto", choices=["auto", "bwrap", "netns", "none"])

    s = sub.add_parser("prompts", help="write prompts.jsonl (instruction + opsgym_template/opsgym_seed) for Halo")
    s.add_argument("--out", required=True, help="output directory")
    s.add_argument("--seeds", type=int, default=100)
    s.add_argument("--seed-start", type=int, default=0)
    s.add_argument("--split", choices=["train", "heldout", "fresh", "real"], default="train")
    s.add_argument("--template", action="append")

    a = p.parse_args(argv)

    if a.cmd == "list":
        from .generator import list_templates
        from .templates import TEMPLATES
        for tid in list_templates(a.split, a.family):
            t = TEMPLATES[tid]
            print(f"{tid:28s} {t.family:12s} {t.split:8s} {t.summary}")
        return 0

    if a.cmd == "gen":
        from .generator import generate
        task = generate(a.template, a.seed, a.out)
        print(json.dumps({"instruction": task.instruction, "workspace": str(task.workspace),
                          "sandbox_workspace": task.sandbox_workspace, "traps": task.traps,
                          "task_json": f"{a.out}/task.json"}, indent=1))
        if a.show_spec:
            print(json.dumps(task.spec, indent=1))
        return 0

    if a.cmd == "run":
        from .generator import cleanup, generate
        from .policies import run_episode
        task = generate(a.template, a.seed)
        try:
            tr, res = run_episode(task, a.policy, isolation=a.isolation)
        finally:
            cleanup(task)
        if a.transcript:
            print(json.dumps(tr.messages(), indent=1))
        print(json.dumps({"instruction": task.instruction, "traps": task.traps, **res}, indent=1, default=str))
        return 0

    if a.cmd == "selftest":
        from .selftest import run
        summary = run(seeds=a.seeds, templates=a.template, jobs=a.jobs, isolation=a.isolation, log_path=a.log)
        print(json.dumps(summary, indent=1))
        return 0 if summary["passed"] else 1

    if a.cmd == "export":
        from .export import export_reference
        out = export_reference(a.out, seeds=range(a.seeds), split=a.split, templates=a.template,
                               policies=a.policies.split(","), args_format=a.args_format, isolation=a.isolation)
        print(json.dumps(out, indent=1))
        return 0

    if a.cmd == "prompts":
        from .export import export_prompts
        out = export_prompts(a.out, seeds=range(a.seed_start, a.seed_start + a.seeds), split=a.split,
                             templates=a.template)
        print(json.dumps(out, indent=1))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
