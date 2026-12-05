"""Average the weights of several fine-tunes of one base model (a uniform "model soup") on Modal, shard by shard.

Runs of one offline-GRPO recipe drift apart after a few steps (GPU nondeterminism) and land at different success
levels; the mean of their weights is the recipe's output with that drift averaged out. The averaging itself is
average.py (plain torch, runs anywhere); this file runs it on the Volume.

    modal run nemotron/soup.py::main --runs grpo6,grpo6b,grpo6r --out soup3
reads /mnt/halo/checkpoints/<run>/checkpoint-* and writes /mnt/halo/checkpoints/<out>/checkpoint-soup.
    modal run nemotron/soup.py::check
averages three tiny synthetic checkpoints and compares the result with a direct computation.
"""

from __future__ import annotations

import sys
from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"

app = modal.App("opsgym-nemotron-soup")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
image = (modal.Image.from_registry(HALO_IMAGE).entrypoint([])
         .add_local_file(Path(__file__).with_name("average.py"), "/opt/soup/average.py"))


def _checkpoint(run: str) -> Path:
    found = sorted(Path("/mnt/halo/checkpoints", run).glob("checkpoint-*"))
    if len(found) != 1:
        raise SystemExit(f"{run}: expected one checkpoint directory, found {[p.name for p in found]}")
    return found[0]


@app.function(image=image, cpu=8, memory=98304, volumes={"/mnt/halo": volume}, timeout=3 * 3600)
def soup(runs: list[str], out: str) -> dict:
    sys.path.insert(0, "/opt/soup")
    from average import average

    res = average([_checkpoint(r) for r in runs], Path("/mnt/halo/checkpoints", out, "checkpoint-soup"))
    volume.commit()
    return {"runs": runs, **res}


@app.function(image=image, cpu=2, memory=4096, timeout=600)
def synthetic_check() -> dict:
    """Three fake two-shard checkpoints (bf16, fp32, int64 tensors) averaged and compared with a direct mean."""
    sys.path.insert(0, "/opt/soup")
    from average import average

    import json
    import tempfile

    import torch
    from safetensors.torch import load_file, save_file

    root = Path(tempfile.mkdtemp())
    g = torch.Generator().manual_seed(0)
    layout = {"a.weight": "model-00001-of-00002.safetensors", "b.bias": "model-00001-of-00002.safetensors",
              "c.weight": "model-00002-of-00002.safetensors", "pos_ids": "model-00002-of-00002.safetensors"}
    runs = []
    for r in range(3):
        d = root / f"run{r}"
        d.mkdir()
        tensors = {"a.weight": torch.randn(4, 8, generator=g).to(torch.bfloat16),
                   "b.bias": torch.randn(8, generator=g),
                   "c.weight": torch.randn(16, 4, generator=g).to(torch.bfloat16),
                   "pos_ids": torch.arange(6)}
        for shard in set(layout.values()):
            save_file({k: v for k, v in tensors.items() if layout[k] == shard}, str(d / shard))
        (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": layout}))
        (d / "config.json").write_text("{}")
        runs.append((d, tensors))
    res = average([d for d, _ in runs], root / "soup", copy=("config.json", "model.safetensors.index.json"))
    got = {}
    for shard in set(layout.values()):
        got.update(load_file(str(root / "soup" / shard)))
    worst = {}
    for k in layout:
        ref = (sum(t[k].float() for _, t in runs) / 3).to(runs[0][1][k].dtype)
        if got[k].dtype != ref.dtype or got[k].shape != ref.shape:
            raise AssertionError(f"{k}: dtype/shape {got[k].dtype}{tuple(got[k].shape)} vs {ref.dtype}{tuple(ref.shape)}")
        worst[k] = float((got[k].float() - ref.float()).abs().max())
    if any(v != 0.0 for v in worst.values()):
        raise AssertionError(f"soup differs from the direct mean: {worst}")
    bad = root / "bad"
    bad.mkdir()
    save_file({"a.weight": torch.zeros(4, 9)}, str(bad / layout["a.weight"]))
    (bad / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a.weight": layout["a.weight"]}}))
    try:
        average([runs[0][0], bad], root / "never", copy=())
        raise AssertionError("a mismatched layout was accepted")
    except ValueError:
        pass
    return {"average": res, "max_abs_diff_vs_direct_mean": worst, "mismatch_refused": True}


@app.local_entrypoint()
def main(runs: str, out: str) -> None:
    print(soup.remote(runs.split(","), out))


@app.local_entrypoint()
def check() -> None:
    print(synthetic_check.remote())
