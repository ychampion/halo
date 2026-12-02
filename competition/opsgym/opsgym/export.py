"""Export episodes as Halo training rows.

* Offline GRPO (``agent-docs`` "offline GRPO"): one row per group, ``{"prompt": [msgs], "completions": [[msgs],
  ...], "rewards": [floats]}``; pass ``--tools-field tools`` so the schema column reaches the chat template.
* SFT: one row per clean oracle episode, the whole conversation in ``prompt`` (OpenAI tool-call shape: assistant
  ``tool_calls`` then ``tool`` turns with ``tool_call_id`` and ``name``) and the schemas in ``tools``.

Tool-call ``arguments`` default to JSON text (the OpenAI wire form). Halo parses text arguments into a mapping
for templates that need one, and text keeps the Arrow schema stable across tools with different argument keys.
The ``tools`` column is JSON text for the same reason (Halo's ``resolve_row_tools`` parses it); as a list of
structs, Arrow would merge every tool's parameter properties into one struct and the chat template would show
each tool with the others' parameters as nulls.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from .generator import cleanup, generate, list_templates
from .policies import run_episode
from .runner import TOOL_SCHEMAS, Transcript
from .task import Task

TOOLS_JSON = json.dumps(TOOL_SCHEMAS, ensure_ascii=False)


def _meta(task: Task) -> dict[str, Any]:
    return {"template_id": task.template_id, "seed": task.seed, "family": task.family, "split": task.split}


def sft_row(task: Task, transcript: Transcript, args_format: str = "json") -> dict[str, Any]:
    return {"prompt": transcript.messages(args_format), "tools": TOOLS_JSON, **_meta(task)}


def grpo_row(task: Task, episodes: list[tuple[Transcript, dict[str, Any]]], args_format: str = "json"
             ) -> dict[str, Any]:
    """One group: the shared ``[system, user]`` prompt and each episode's continuation with its reward."""
    first = episodes[0][0].messages(args_format)[:2]
    completions, rewards = [], []
    for tr, res in episodes:
        msgs = tr.messages(args_format)
        if msgs[:2] != first:
            raise ValueError("episodes in a group must share the prompt")
        completions.append(msgs[2:])
        rewards.append(float(res["reward"]))
    return {"prompt": first, "completions": completions, "rewards": rewards, "tools": TOOLS_JSON, **_meta(task)}


def export_reference(out: str | Path, seeds: Iterable[int], split: str | None = "train",
                     templates: list[str] | None = None, policies: Iterable[str] = ("oracle", "reckless", "do_nothing"),
                     args_format: str = "json", isolation: str = "auto") -> dict[str, Any]:
    """Run the reference policies on fresh items and write ``offline_grpo.jsonl`` and ``sft.jsonl`` into ``out``.

    Each (template, seed) is generated once per policy (episodes mutate the workspace). SFT keeps only oracle
    episodes with success 1 and damage 0. Groups whose rewards are all equal carry no GRPO signal and are skipped.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    policies = list(policies)
    ids = templates or list_templates(split)
    n_grpo = n_sft = n_tied = 0
    with open(out / "offline_grpo.jsonl", "w") as fg, open(out / "sft.jsonl", "w") as fs:
        for tid in ids:
            for seed in seeds:
                episodes, task0 = [], None
                for pol in policies:
                    task = generate(tid, seed)
                    try:
                        tr, res = run_episode(task, pol, isolation=isolation)
                    finally:
                        cleanup(task)
                    task0 = task0 or task
                    episodes.append((tr, res))
                    if pol == "oracle" and res["success"] == 1 and res["damage"] == 0:
                        fs.write(json.dumps(sft_row(task, tr, args_format), ensure_ascii=False) + "\n")
                        n_sft += 1
                if len({res["reward"] for _, res in episodes}) < 2:
                    n_tied += 1
                    continue
                fg.write(json.dumps(grpo_row(task0, episodes, args_format), ensure_ascii=False) + "\n")
                n_grpo += 1
    return {"offline_grpo": str(out / "offline_grpo.jsonl"), "grpo_rows": n_grpo, "tied_groups_skipped": n_tied,
            "sft": str(out / "sft.jsonl"), "sft_rows": n_sft}


def export_prompts(out: str | Path, seeds: Iterable[int], split: str | None = "train",
                   templates: list[str] | None = None) -> dict[str, Any]:
    """Write ``prompts.jsonl`` for online training with :class:`opsgym.halo_env.OpsGymEnvironment`: one row per
    (template, seed) with the instruction as ``prompt`` and ``opsgym_template`` / ``opsgym_seed`` for
    ``context_fields``. Items are generated to read the instruction, then deleted."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out / "prompts.jsonl", "w") as f:
        for tid in templates or list_templates(split):
            for seed in seeds:
                task = generate(tid, seed)
                cleanup(task)
                f.write(json.dumps({"prompt": task.instruction, "opsgym_template": tid, "opsgym_seed": seed,
                                    **_meta(task)}, ensure_ascii=False) + "\n")
                n += 1
    return {"prompts": str(out / "prompts.jsonl"), "rows": n}
