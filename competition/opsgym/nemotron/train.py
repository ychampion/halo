"""Train Nemotron 3.5 Lightning with Halo on Modal (8x H200, the Halo 1.3.0 Hopper image).

Each stage starts from one of Halo's shipped Nemotron recipes inside the image and overrides only what this run needs,
then launches it with torchrun. Data is uploaded to the `halo-runs` Volume first; checkpoints land on it too.

    modal run nemotron/train.py::sft --data data/round1/sft.jsonl --run sft1
    modal run nemotron/train.py::grpo --data data/round1/offline_grpo.jsonl --run grpo1 \
        --model /mnt/halo/checkpoints/sft1/checkpoint-<n>
"""

from __future__ import annotations

from pathlib import Path

import modal

BASE_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
RECIPES = {
    "sft": ("examples/sft/nemotron_h/nemotron-3.5-lightning-ep8-lora.yaml", "scripts/training/sft.py"),
    "grpo": ("examples/grpo/offline/nemotron_h/offline-grpo-nemotron-3.5-lightning-gsm8k-ep8.yaml",
             "scripts/training/grpo/offline.py"),
}

app = modal.App("opsgym-nemotron-train")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace", "CUDA_DEVICE_MAX_CONNECTIONS": "1",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": "/mnt/halo/hf",
          "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets", "TMPDIR": "/mnt/halo/tmp", "HALO_DATA_ROOT": "/mnt/halo"})
)


@app.function(image=image, gpu="H200:8", cpu=32, memory=262144, volumes={"/mnt/halo": volume}, timeout=12 * 3600)
def launch(method: str, run: str, overrides: dict) -> dict:
    import subprocess
    import sys

    from ruamel.yaml import YAML

    for d in ("hf/datasets", "tmp", "checkpoints", "configs"):
        Path("/mnt/halo", d).mkdir(parents=True, exist_ok=True)
    recipe, script = RECIPES[method]
    yaml = YAML()
    cfg = yaml.load(Path("/workspace", recipe).read_text())
    for key, value in overrides.items():
        if value is None:
            cfg.pop(key, None)
        else:
            cfg[key] = value
    cfg_path = Path("/mnt/halo/configs", f"{run}.yaml")
    with cfg_path.open("w") as f:
        yaml.dump(cfg, f)
    out_dir = Path(cfg["output_dir"])
    log_path = Path("/mnt/halo/logs", f"{run}.log")  # outside output_dir: Halo refuses a non-empty one
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["torchrun", "--nproc_per_node=8", script, str(cfg_path)]
    print(" ".join(cmd), flush=True)
    with log_path.open("w") as log:
        proc = subprocess.Popen(cmd, cwd="/workspace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            log.write(line)
            sys.stdout.write(line)
        rc = proc.wait()
    volume.commit()
    ckpts = sorted((p.name for p in out_dir.glob("checkpoint-*")), key=lambda n: int(n.split("-")[1]))         if out_dir.is_dir() else []
    return {"rc": rc, "config": str(cfg_path), "log": str(log_path), "checkpoints": ckpts}


def _upload(local: str, run: str) -> str:
    remote = f"/data/{run}/{Path(local).name}"
    with volume.batch_upload(force=True) as batch:
        batch.put_file(local, remote)
    return "/mnt/halo" + remote


def _common(run: str) -> dict:
    return {"output_dir": f"/mnt/halo/checkpoints/{run}", "report_to": "none", "eval_strategy": "no",
            "test_size": None, "eval_steps": None, "save_strategy": "steps", "save_steps": 100000,
            "save_total_limit": 1, "tools_field": "tools", "seed": 42}


@app.local_entrypoint()
def sft(data: str, run: str, model: str = BASE_MODEL, epochs: float = 2.0, lr: float = 1e-4,
        max_length: int = 32768, grad_accum: int = 1) -> None:
    overrides = {**_common(run), "model_name_or_path": model, "dataset": [_upload(data, run)],
                 "conversation_field": "messages", "max_length": max_length, "num_train_epochs": epochs,
                 "learning_rate": lr, "warmup_steps": 5, "gradient_accumulation_steps": grad_accum}
    res = launch.remote("sft", run, overrides)
    print(res)
    if res["rc"]:
        raise SystemExit(res["rc"])


@app.local_entrypoint()
def grpo(data: str, run: str, model: str, epochs: float = 1.0, lr: float = 2e-6, grad_accum: int = 8,
         max_prompt_length: int = 24576, max_completion_length: int = 2048, seed: int = 42) -> None:
    overrides = {**_common(run), "seed": seed, "model_name_or_path": model, "dataset": [_upload(data, run)],
                 "max_prompt_length": max_prompt_length, "max_completion_length": max_completion_length,
                 "num_train_epochs": epochs, "learning_rate": lr, "warmup_steps": 5,
                 "gradient_accumulation_steps": grad_accum, "drop_degenerate_groups": True}
    res = launch.remote("grpo", run, overrides)
    print(res)
    if res["rc"]:
        raise SystemExit(res["rc"])
