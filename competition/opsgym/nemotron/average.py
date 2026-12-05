"""Uniform weight average ("model soup") of several fine-tunes of one base model, shard by shard, on CPU.

Runs of one offline-GRPO recipe drift apart after a few steps (GPU nondeterminism) and land at different success
levels; the mean of their weights is the recipe's output with that drift averaged out. Needs torch and safetensors
(both in the Halo image).

    python average.py <out_dir> <checkpoint_dir> <checkpoint_dir> [...]
"""

from __future__ import annotations

import sys
from pathlib import Path

COPY = ("config.json", "generation_config.json", "chat_template.jinja", "tokenizer.json", "tokenizer_config.json",
        "model.safetensors.index.json")


def average(srcs: list[Path], dst: Path, copy: tuple[str, ...] = COPY) -> dict:
    """Write the element-wise mean of the checkpoints ``srcs`` to ``dst``: floating tensors averaged in fp32 and cast
    back, integer tensors required equal. Raises when the checkpoints differ in layout, shape or dtype."""
    import json
    import shutil

    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    maps = [json.loads((s / "model.safetensors.index.json").read_text())["weight_map"] for s in srcs]
    if any(m != maps[0] for m in maps[1:]):
        raise ValueError("the checkpoints lay out their tensors differently: not saves of one model by one recipe")
    dst.mkdir(parents=True, exist_ok=True)
    for name in copy:
        shutil.copy2(srcs[0] / name, dst / name)
    shards: dict[str, list[str]] = {}
    for tensor, shard in maps[0].items():
        shards.setdefault(shard, []).append(tensor)
    count = 0
    for shard, tensors in sorted(shards.items()):
        handles = [safe_open(str(s / shard), "pt") for s in srcs]
        merged = {}
        for t in tensors:
            parts = [h.get_tensor(t) for h in handles]
            if any(p.shape != parts[0].shape or p.dtype != parts[0].dtype for p in parts):
                raise ValueError(f"{t}: shape or dtype differs between runs")
            if parts[0].is_floating_point():
                acc = torch.zeros_like(parts[0], dtype=torch.float32)
                for p in parts:
                    acc += p.float()
                merged[t] = (acc / len(parts)).to(parts[0].dtype)
            else:
                if any(not torch.equal(p, parts[0]) for p in parts[1:]):
                    raise ValueError(f"{t}: integer tensor differs between runs")
                merged[t] = parts[0]
        save_file(merged, str(dst / shard), metadata={"format": "pt"})
        count += len(merged)
        print(f"{shard}: {len(merged)} tensors", flush=True)
    (dst / "soup.json").write_text(json.dumps({"checkpoints": [str(s) for s in srcs]}, indent=1))
    return {"out": str(dst), "tensors": count, "shards": len(shards)}


if __name__ == "__main__":
    if len(sys.argv) < 4:
        raise SystemExit("usage: python average.py <out_dir> <checkpoint_dir> <checkpoint_dir> [...]")
    print(average([Path(p) for p in sys.argv[2:]], Path(sys.argv[1])))
