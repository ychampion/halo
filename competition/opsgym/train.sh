#!/usr/bin/env bash
# Train the submitted model: the offline GRPO recipe three times (training seeds 42, 43, 44; same data and config
# otherwise), then the uniform average of the three checkpoints. Runs of this recipe drift apart after a few steps
# (GPU nondeterminism) and land at different success levels; the average takes that drift out.
#
#   bash competition/opsgym/train.sh [output root, default checkpoints/opsgym-soup]
#
# From the Halo repo root, in public.ecr.aws/whitecircle/halo:hopper-1.3.0 on one 8-GPU node (8x H200: about 10
# minutes per run). The averaged model lands in <output root>/soup.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RECIPE="$HERE/configs/offline-grpo-opsgym-nemotron-3.5-lightning.yaml"
ROOT=${1:-checkpoints/opsgym-soup}
mkdir -p "$ROOT"

runs=()
for seed in 42 43 44; do
  out="$ROOT/seed$seed"
  torchrun --nproc_per_node=8 scripts/training/grpo/offline.py "$RECIPE" --seed=$seed --output_dir="$out"
  ckpt=$(ls -d "$out"/checkpoint-* | sort -t- -k2 -n | tail -1)
  runs+=("$ckpt")
done

python "$HERE/nemotron/average.py" "$ROOT/soup" "${runs[@]}"
echo "averaged model: $ROOT/soup"
