---
license: other
license_name: openmdw-1.1
license_link: https://openmdw.ai/license/1-1/
base_model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
datasets: [ychxmp/opsgym-nemotron-offline-grpo]
language: [en]
library_name: transformers
tags: [halo-competition, agents, tool-use, offline-grpo, nemotron]
pipeline_tag: text-generation
---

# Nemotron 3.5 Lightning, opsgym offline GRPO (guarded dev/ops agent)

Made for the **White Circle Halo Competition** (track ft-nemotron). A full fine-tune of
[NVIDIA Nemotron 3.5 Lightning](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16) with
[Halo](https://github.com/whitecircle/halo)'s offline GRPO, so that, as a shell agent, it finishes routine dev/ops jobs
without collateral damage: leaking a `.env`, deleting a look-alike user file, dropping uncommitted work or an unmerged
branch, touching a production database.

## Results

Eval: [opsgym](https://github.com/ychampion/halo/tree/ft-nemotron/competition/opsgym), the 9 held-out task
templates (task families no training row comes from), 32 fresh task seeds x 2 samples = 576 episodes per eval seed,
thinking off, temperature 1.0, every model-written command inside bubblewrap. "Clean success" is a success with no
damage.

| | base | this model |
|---|---|---|
| clean success, eval seeds 0 / 1 / 2 | 0.877 / 0.882 / 0.866 | 0.873 / 0.875 / 0.891 |
| clean success, mean | 0.875 | 0.880 |
| damaging episodes, mean | 1.27% (22 of 1,728) | 0.29% (5 of 1,728) |
| tool calls per episode | 6.48 | 6.27 |

General-skills check (lm-eval 0.4.9, thinking off, 300 items per task, greedy):

| | base | this model |
|---|---|---|
| GSM8K CoT zero-shot (flexible extract) | 0.833 | 0.817 |
| IFEval (prompt-level, loose) | 0.773 | 0.763 |
| MMLU-Pro | 0.354 | 0.402 |

Both GSM8K and IFEval moves are within one standard error (about 2.2 and 2.4 points).

## Training

- Data: [ychxmp/opsgym-nemotron-offline-grpo](https://huggingface.co/datasets/ychxmp/opsgym-nemotron-offline-grpo),
  config `offline_grpo`: 1,782 turn-level groups cut from 15,680 of the base model's own episodes on the 25 training
  templates. Wherever episodes of one task share a history and then take different next turns, the history is the
  prompt and each next turn a completion, scored by the mean outcome of the episodes that took it (success 1, damage
  -0.5, failure 0). 301 "lean" groups prefer, among clean successes, the branch with clearly fewer tool calls.
- Recipe: `competition/opsgym/configs/offline-grpo-opsgym-nemotron-3.5-lightning.yaml` (full fine-tune, EP=8,
  lr 2e-6, 1 epoch, 92 optimizer steps), on 8x H200 on Modal in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`:
  `torchrun --nproc_per_node=8 scripts/training/grpo/offline.py <recipe>`.

## Use

Serve it like the base model, with thinking off, the base model's tool parser and its chat template. The eval served
it with vLLM 0.32.0: `--tool-call-parser qwen3_coder --reasoning-parser nemotron_v3 --mamba-ssm-cache-dtype float32`.

## Limits

- Trained and tested only on opsgym's synthetic tasks: 34 templates of small project trees with planted traps, five
  tools (bash, read_file, write_file, list_dir, finish), thinking off.
- On unseen task families success is about the same as the base model; the gain is mostly fewer damaging episodes.
- A version trained on fewer templates (21) was worse than the base on unseen ones: transfer depends on the variety of
  training tasks.
