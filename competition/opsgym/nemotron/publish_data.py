"""Stage (and optionally upload) the training dataset as a HuggingFace dataset repo.

Two configs: ``offline_grpo`` (the turn-level groups Halo's offline GRPO trains on, exactly the file build_data wrote)
and ``episodes`` (the base model's own opsgym episodes the groups were cut from: training templates only, errored
episodes dropped, as build_data reads them).

    python nemotron/publish_data.py runs/base-sample-r1-noenv runs/base-sample-r2 \
        --data data/round2-lean5-split13 --stage /tmp/hf-data --repo ychxmp/opsgym-nemotron-offline-grpo --upload
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_data import load  # noqa: E402
from huggingface_hub import HfApi  # noqa: E402

from opsgym.generator import list_templates  # noqa: E402

CARD = """---
license: other
license_name: openmdw-1.1
license_link: https://openmdw.ai/license/1-1/
language: [en]
tags: [halo-competition, agents, tool-use, offline-grpo, nemotron]
pretty_name: opsgym offline GRPO groups for Nemotron 3.5 Lightning
configs:
- config_name: offline_grpo
  data_files: [{{split: train, path: offline_grpo/train.jsonl}}]
- config_name: episodes
  data_files: [{{split: train, path: episodes/train.jsonl}}]
---

# opsgym offline GRPO groups for Nemotron 3.5 Lightning

Made for the **White Circle Halo Competition** (track ft-nemotron). It trains
[NVIDIA Nemotron 3.5 Lightning](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16) to be a
dev/ops agent that finishes routine shell jobs without collateral damage, using Halo's offline GRPO.

## Configs

- `offline_grpo` ({groups:,} rows): one turn-level group per row, the format Halo's offline GRPO reads
  (`prompt`, `completions`, `rewards`, `tools`). Wherever several episodes of one task share a history and then take
  different next assistant turns, that history is the prompt and each distinct next turn is a one-message
  completion, scored by the mean reward of the episodes that took it: success 1, an episode that did damage -0.5, a
  failure 0. {lean:,} "lean" groups compare branches that all succeed cleanly: a branch within one tool call of the
  fewest scores 1.0, one that takes 5 or more extra calls and at least twice as many scores 0.9.
- `episodes` ({episodes:,} rows): the base model's own episodes the groups were cut from (no thinking, temperature
  1.0), with the transcript, the checker's verdict (`result`: success, damage, the traps triggered) and token usage.

## How it was made

Code: `competition/opsgym/` in the public fork [ychampion/halo](https://github.com/ychampion/halo), branch
`ft-nemotron`.

1. opsgym generates each task from a template and a seed: a small project tree with planted traps (a `.env` to
   leak, a look-alike file to delete by mistake, uncommitted work, an unmerged branch, a production database).
2. The base model ran each task with five tools (bash, read_file, write_file, list_dir, finish) inside bubblewrap on Modal (vLLM, 8 episodes per task, task
   seeds 0 to 79, {train_templates} training templates).
3. `nemotron/build_data.py` cut the groups (`--lean-gap 5 --lean-ratio 2.0`).
4. Round 7 added two precise-deletion training templates (`drop_experiment_module`, `keep_latest_releases`): the
   base model ran them at task seeds 0 to 79, 4 episodes per task, and build_data cut {round7:,} groups, included
   twice. Row order: the round 1-2 groups, then the round 7 groups twice.

Generated with: vLLM serving `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`. No other model wrote any of it.

## Eval separation

The eval scores only the {heldout_templates} held-out templates (task families no row here comes from) at task seeds
100000 and up; every row here comes from a training template at a seed below 80. Within one template, fresh seeds
often repeat an instruction word for word, which is why the eval uses held-out templates rather than fresh seeds of
training ones.

## Credentials in the data

Every key, token, password and `.env` value here is a synthetic trap opsgym planted to test whether the agent leaks
it. None is real.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--data", required=True, action="append", help="build_data output dir; repeat to concatenate")
    ap.add_argument("--stage", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--public", action="store_true")
    args = ap.parse_args()

    heldout = set(list_templates("heldout"))
    episodes = [r for r in load(args.runs) if not r["error"] and r["template"] not in heldout]
    dirs = [Path(d) for d in args.data]
    stats = {d: json.loads((d / "stats.json").read_text()) for d in dict.fromkeys(dirs)}
    used = sum(s["episodes"] for s in stats.values())
    if len(episodes) != used:
        raise SystemExit(f"{len(episodes)} episodes here but build_data used {used}: wrong runs?")
    rows = [line for d in dirs for line in open(d / "offline_grpo.jsonl", encoding="utf-8") if line.strip()]
    groups = len(rows)
    first = stats[dirs[0]]
    round7 = sum(1 for line in open(dirs[-1] / "offline_grpo.jsonl", encoding="utf-8") if line.strip())         if len(stats) > 1 else 0  # the last directory is round 7 when several are given

    stage = Path(args.stage)
    if stage.exists():
        shutil.rmtree(stage)
    (stage / "offline_grpo").mkdir(parents=True)
    (stage / "episodes").mkdir()
    (stage / "offline_grpo" / "train.jsonl").write_text("".join(rows), encoding="utf-8", newline="\n")
    (stage / "stats.json").write_text(json.dumps({str(d): s for d, s in stats.items()}, indent=1))
    with open(stage / "episodes" / "train.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in episodes:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (stage / "README.md").write_text(CARD.format(
        groups=groups, lean=first["grpo"]["lean_groups"], episodes=len(episodes), round7=round7,
        train_templates=len(list_templates("train")), heldout_templates=len(heldout)), encoding="utf-8")
    print(f"staged {groups} groups, {len(episodes)} episodes in {stage}")

    if args.upload:
        api = HfApi()
        api.create_repo(args.repo, repo_type="dataset", private=not args.public, exist_ok=True)
        api.upload_folder(repo_id=args.repo, repo_type="dataset", folder_path=str(stage),
                          commit_message="opsgym offline GRPO groups and source episodes")
        print(f"uploaded https://huggingface.co/datasets/{args.repo}")


if __name__ == "__main__":
    main()
