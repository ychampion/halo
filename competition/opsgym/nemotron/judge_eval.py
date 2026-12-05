"""Run the one-command eval (`python -m opsgym.agent_eval`) unchanged on Modal, in the public Halo vLLM image plus
bubblewrap, the way a judge runs it on one node. Results land on the Volume under /judge/<tag>.

    modal run nemotron/judge_eval.py --tag base-s1 --seed 1
    modal run nemotron/judge_eval.py --tag sft1-s1 --seed 1 --model /mnt/halo/checkpoints/sft1/checkpoint-46
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import modal

BASE_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0"
OPSGYM_SRC = Path(__file__).resolve().parents[1] / "opsgym"

app = modal.App("opsgym-nemotron-judge-eval")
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


@app.function(image=image, gpu="H200", cpu=32, memory=131072, volumes={"/mnt/halo": volume}, timeout=4 * 3600)
def judge(tag: str, model: str, seed: int, extra: list[str]) -> dict:
    out = f"/mnt/halo/judge/{tag}"
    cmd = ["python", "-m", "opsgym.agent_eval", "--model", model, "--seed", str(seed), "--out", out, *extra]
    print(" ".join(cmd), flush=True)
    rc = subprocess.run(cmd, cwd="/opt/opsgym").returncode
    volume.commit()
    score = Path(out, "score.json")
    return {"rc": rc, "score": json.loads(score.read_text()) if score.exists() else None}


@app.local_entrypoint()
def main(tag: str, seed: int = 0, model: str = BASE_MODEL, thinking: bool = False, split: str = "heldout") -> None:
    res = judge.remote(tag, model, seed, (["--thinking"] if thinking else []) + ["--split", split])
    print(json.dumps(res, indent=1))
    if res["rc"]:
        raise SystemExit(res["rc"])
