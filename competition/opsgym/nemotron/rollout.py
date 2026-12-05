"""Roll opsgym episodes against a vLLM-served model on Modal: baseline evals and training-data sampling.

One container = one H200 running `vllm serve` plus a thread pool of opsgym episodes against it. Results land on the
`halo-runs` Volume under /opsgym/<tag>/shard-<k>.jsonl, one line per episode.

    modal run nemotron/rollout.py --tag base-eval-nothink --mode eval
    modal run nemotron/rollout.py --tag base-sample --mode sample --seeds 40 --n 8 --shards 4
    modal run nemotron/rollout.py --tag sft1-eval --mode eval --model /mnt/halo/checkpoints/<run>/checkpoint-<n>
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import modal

BASE_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0"
OPSGYM_SRC = Path(__file__).resolve().parents[1] / "opsgym"

app = modal.App("opsgym-nemotron-rollout")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .apt_install("git", "sqlite3", "bubblewrap")
    .run_commands("ln -sf \"$(command -v python3)\" /usr/local/bin/python && python --version")
    .env({"HF_HOME": "/mnt/halo/hf", "PYTHONPATH": "/opt/opsgym", "GIT_AUTHOR_NAME": "dev",
          "GIT_AUTHOR_EMAIL": "dev@example.com", "GIT_COMMITTER_NAME": "dev", "GIT_COMMITTER_EMAIL": "dev@example.com"})
    .add_local_dir(OPSGYM_SRC, "/opt/opsgym/opsgym", ignore=["__pycache__"])
)


@app.function(image=image, gpu="H200", cpu=32, memory=131072, volumes={"/mnt/halo": volume}, timeout=8 * 3600)
def rollout(shard: dict) -> dict:
    from opsgym.agent_eval import run_items, start_vllm
    from opsgym.runner import detect_isolation

    cfg = shard["cfg"]
    if detect_isolation() != "bwrap":  # model-written commands run only inside bubblewrap
        raise RuntimeError(f"bubblewrap is unavailable here (isolation {detect_isolation()!r}); refusing to run")
    start_vllm(cfg["model"], cfg["max_len"])
    out_dir = Path("/mnt/halo/opsgym") / cfg["tag"]
    t0 = time.time()
    done = run_items(shard["items"], cfg, out_dir / f"shard-{shard['index']:03d}.jsonl",
                     progress=f"shard {shard['index']}: ")
    (out_dir / "cfg.json").write_text(json.dumps({**cfg, "isolation": detect_isolation()}, indent=1))
    volume.commit()
    return {"shard": shard["index"], "episodes": done, "seconds": round(time.time() - t0),
            "path": str(out_dir / f"shard-{shard['index']:03d}.jsonl")}


def _items(mode: str, seeds: int, n: int, seed_start: int | None, templates: str = "") -> list[dict]:
    import sys

    sys.path.insert(0, str(OPSGYM_SRC.parent))
    from opsgym.agent_eval import EVAL_SEED_START, eval_items, sample_items

    if mode == "eval":
        if seed_start is not None and seed_start != EVAL_SEED_START:
            raise SystemExit("eval mode takes its seeds from opsgym.agent_eval (eval seed 0)")
        return eval_items(seeds, n, 0, include_train=True)
    items = sample_items(seeds, n, 0 if seed_start is None else seed_start)
    if templates:  # sample mode only: a comma-separated subset of the training templates
        want = set(templates.split(","))
        unknown = want - {i["template"] for i in items}
        if unknown:
            raise SystemExit(f"not training templates: {sorted(unknown)}")
        items = [i for i in items if i["template"] in want]
    return items


@app.local_entrypoint()
def main(tag: str, mode: str = "eval", model: str = BASE_MODEL, seeds: int = 16, n: int = 2,
         seed_start: int = -1, shards: int = 1, thinking: bool = False, temperature: float = 1.0,
         top_p: float = 0.95, max_turns: int = 30, max_tokens: int = 4096, max_len: int = 49152,
         concurrency: int = 48, efficiency: bool = False, templates: str = "") -> None:
    items = _items(mode, seeds, n, None if seed_start < 0 else seed_start, templates)
    cfg = {"tag": tag, "mode": mode, "model": model, "thinking": thinking, "temperature": temperature,
           "top_p": top_p, "max_turns": max_turns, "max_tokens": max_tokens, "max_len": max_len,
           "concurrency": concurrency, "efficiency": efficiency}
    jobs = [{"index": k, "cfg": cfg, "items": items[k::shards]} for k in range(shards)]
    print(f"{len(items)} episodes over {shards} shard(s), tag {tag}")
    for res in rollout.map(jobs):
        print(res)
