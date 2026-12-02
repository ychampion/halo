"""General-skills regression gate: lm-eval (IFEval, GSM8K CoT, MMLU-Pro subset) against a vLLM-served model on Modal,
thinking off as the agent runs. Run it on the base model and on each trained checkpoint; results land on the Volume
under /general/<tag>.

    modal run nemotron/general.py --tag base
    modal run nemotron/general.py --tag sft1 --model /mnt/halo/checkpoints/sft1/checkpoint-<n>
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import modal

BASE_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0"
TASKS = "ifeval,gsm8k_cot_zeroshot,mmlu_pro"

app = modal.App("opsgym-nemotron-general")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
# The rollout job's image, unchanged: lm-eval is installed into its own venv when the container starts, as its
# dependencies would otherwise replace vLLM's packages (and a build-time venv here broke Modal's own runtime).
image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .apt_install("git", "sqlite3", "bubblewrap")
    .run_commands("ln -sf \"$(command -v python3)\" /usr/local/bin/python && python --version")
    .env({"HF_HOME": "/mnt/halo/hf", "PYTHONPATH": "/opt/opsgym"})
)
LM_EVAL = "/tmp/lme/bin/lm_eval"


def _install_lm_eval() -> None:
    subprocess.run("python -m venv /tmp/lme && /tmp/lme/bin/pip install -q 'lm-eval[ifeval,api]==0.4.9' 'transformers>=4.51,<5'",
                   shell=True, check=True)


@app.function(image=image, gpu="H200", cpu=16, memory=65536, volumes={"/mnt/halo": volume}, timeout=6 * 3600)
def general(tag: str, model: str, limit: int) -> dict:
    import urllib.request

    _install_lm_eval()
    help_text = subprocess.run(["vllm", "serve", "--help=all"], capture_output=True, text=True).stdout
    if "--default-chat-template-kwargs" not in help_text:
        raise RuntimeError("this vLLM has no --default-chat-template-kwargs; thinking cannot be pinned off")
    cmd = ["vllm", "serve", model, "--served-model-name", "policy", "--port", "8000",
           "--mamba-ssm-cache-dtype", "float32", "--reasoning-parser", "nemotron_v3", "--max-model-len", "16384",
           "--gpu-memory-utilization", "0.90", "--default-chat-template-kwargs", '{"enable_thinking": false}']
    proc = subprocess.Popen(cmd, stdout=open("/tmp/vllm.log", "w"), stderr=subprocess.STDOUT)
    for _ in range(360):
        if proc.poll() is not None:
            raise RuntimeError("vllm exited:\n" + Path("/tmp/vllm.log").read_text()[-6000:])
        try:
            if urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5).status == 200:
                break
        except Exception:
            time.sleep(10)
    out = Path("/mnt/halo/general") / tag
    out.mkdir(parents=True, exist_ok=True)
    args = [LM_EVAL, "--model", "local-chat-completions", "--model_args",
            "model=policy,base_url=http://127.0.0.1:8000/v1/chat/completions,num_concurrent=64,max_retries=3,"
            "tokenized_requests=False", "--tasks", TASKS, "--apply_chat_template", "--gen_kwargs",
            "max_gen_toks=2048,temperature=0", "--output_path", str(out), "--seed", "1234"]
    if limit:
        args += ["--limit", str(limit)]
    r = subprocess.run(args, capture_output=True, text=True)
    (out / "lm_eval.log").write_text(r.stdout + "\n" + r.stderr)
    volume.commit()
    if r.returncode:
        raise RuntimeError("lm_eval failed:\n" + r.stderr[-4000:])
    table = r.stdout[r.stdout.find("|"):]
    return {"tag": tag, "table": table}


@app.local_entrypoint()
def main(tag: str, model: str = BASE_MODEL, limit: int = 300) -> None:
    res = general.remote(tag, model, limit)
    print(res["table"])
    Path("runs").mkdir(exist_ok=True)
    Path("runs", f"general-{tag}.txt").write_text(res["table"])
    print(json.dumps({"tag": tag, "saved": f"runs/general-{tag}.txt"}))
