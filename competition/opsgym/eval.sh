#!/usr/bin/env bash
# Score a model on opsgym, one eval seed: 576 agent episodes (the 9 held-out task templates no training row comes
# from, x 32 fresh task seeds x 2 samples) against a vLLM server on one GPU, every model-written command inside
# bubblewrap. Prints and writes score.json (clean success, success, damage, tool calls, tokens).
#
#   bash competition/opsgym/eval.sh <model: Hub id or path> [eval seed, default 0] [output dir]
#
# On a host with Docker it runs itself inside public.ecr.aws/whitecircle/halo:vllm-0.32.0 (HF cache: $HF_HOME or
# ~/.cache/huggingface). Inside that image it installs bubblewrap, git and sqlite3 if they are missing.
set -euo pipefail

MODEL=${1:?usage: eval.sh <model> [seed] [out]}
SEED=${2:-0}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
OUT=${3:-competition/results/ft-nemotron/eval-$(basename "$MODEL")-seed$SEED}
IMAGE=public.ecr.aws/whitecircle/halo:vllm-0.32.0

if ! command -v vllm >/dev/null 2>&1; then
  command -v docker >/dev/null 2>&1 || { echo "needs vllm on PATH or docker to run $IMAGE" >&2; exit 1; }
  HF=${HF_HOME:-$HOME/.cache/huggingface}
  mkdir -p "$HF"
  # bubblewrap needs unshare(), which Docker's default seccomp and AppArmor profiles refuse.
  exec docker run --rm --gpus all --ipc=host --entrypoint bash \
    --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
    -e HF_HOME=/hf -v "$HF:/hf" -v "$ROOT:/workspace" -w /workspace \
    "$IMAGE" competition/opsgym/eval.sh "$MODEL" "$SEED" "$OUT"
fi

missing=()
for tool in bwrap git sqlite3; do command -v "$tool" >/dev/null 2>&1 || missing+=("$tool"); done
if ((${#missing[@]})); then
  apt-get update -qq && apt-get install -y -qq bubblewrap git sqlite3 >/dev/null
fi
command -v python >/dev/null 2>&1 || PYTHON=python3
export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"
export GIT_AUTHOR_NAME=dev GIT_AUTHOR_EMAIL=dev@example.com GIT_COMMITTER_NAME=dev GIT_COMMITTER_EMAIL=dev@example.com
exec "${PYTHON:-python}" -m opsgym.agent_eval --model "$MODEL" --seed "$SEED" --out "$OUT"
