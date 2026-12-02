"""Upload a checkpoint from the `halo-runs` Volume to the HuggingFace Hub, from Modal (no 59 GB round trip).

The local HuggingFace token is handed to the function as an ephemeral secret (``Secret.from_dict``), never stored.

    modal run nemotron/publish_model.py --ckpt /mnt/halo/checkpoints/grpo7/checkpoint-80 \
        --repo ychxmp/nemotron-3.5-lightning-opsgym-grpo --card model_card.md
"""

from __future__ import annotations

from pathlib import Path

import modal
from huggingface_hub import HfApi, get_token

app = modal.App("opsgym-nemotron-publish")
volume = modal.Volume.from_name("halo-runs", version=2)
image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub[hf_xet]>=0.34")


# Built from the local token when the app is defined on this machine; never written to the Volume or a named secret.
hf_secret = modal.Secret.from_dict({"HF_TOKEN": get_token() or ""})


@app.function(image=image, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=3 * 3600, cpu=8, memory=16384)
def upload(ckpt: str, repo: str, card: str, private: bool) -> str:
    api = HfApi()
    api.create_repo(repo, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(repo_id=repo, folder_path=ckpt, commit_message="Halo offline GRPO checkpoint",
                      ignore_patterns=["README.md", "scheduler.pt", "optimizer*", "rng_state*", "*.pt"])
    api.upload_file(repo_id=repo, path_or_fileobj=card.encode(), path_in_repo="README.md",
                    commit_message="Model card")
    return f"https://huggingface.co/{repo}"


@app.local_entrypoint()
def main(ckpt: str, repo: str, card: str, private: bool = True) -> None:
    if not get_token():
        raise SystemExit("no local HuggingFace token: run `hf auth login` first")
    print(upload.remote(ckpt, repo, Path(card).read_text(encoding="utf-8"), private))
