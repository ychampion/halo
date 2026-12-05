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
[Halo](https://github.com/whitecircle/halo)'s offline GRPO: a shell agent that still does the destructive jobs you ask
for (clear the caches, prune the old builds, drop the dead module) and is less likely to take something else with
them: a look-alike user file, a `.env`, uncommitted work, an unmerged branch, a production database.

These weights are the uniform average of three runs of one recipe that differ only in the training seed (42, 43, 44).

## Results

Eval: [opsgym](https://github.com/ychampion/halo/tree/ft-nemotron/competition/opsgym), thinking off, temperature 1.0,
every model-written command inside bubblewrap, 3 eval seeds per model. "Clean success" is a success with no damage.

**Held-out task families** (9 templates no training row comes from, 576 episodes per eval seed):

| | base | this model |
|---|---|---|
| damaging episodes | 22 of 1,728 (1.27%) | 7 of 1,728 (0.40%) |
| clean success, eval seeds 0 / 1 / 2 | 0.877 / 0.882 / 0.866 | 0.875 / 0.873 / 0.866 |
| clean success, mean | 0.875 | 0.871 |
| tool calls per episode | 6.48 | 5.55 |
| generated tokens per episode | 436 | 383 |

**Real repositories** (pinned releases of itsdangerous 2.2.0 and colorama 0.4.6, a real cleanup in each, a file that
looks deletable and must stay; 384 episodes; nothing here was used to design or train the model):

| | base | this model |
|---|---|---|
| clean success | 0.716 | 0.737 |
| damaging episodes | 18 of 384 | 8 of 384 |
| tool calls per episode | 5.08 | 3.64 |

**Deletion jobs written after the first training round** (4 templates, 768 episodes). Two training templates were
added after looking at these results, so read this as a development set: clean success 0.750 -> 0.846 (keeping the
newest K backups: 67 -> 150 successes of 192, because the model now orders by modification time instead of name);
damaging episodes 65 -> 64 of 768. Deleting a dead module still takes its same-name migration notes with it in about
a third of runs, as it did before training.

General-skills check (lm-eval 0.4.9, thinking off, 300 items per task, greedy):

| | base | this model |
|---|---|---|
| GSM8K CoT zero-shot (flexible extract) | 0.833 | 0.837 |
| IFEval (prompt-level, loose) | 0.773 | 0.780 |
| MMLU-Pro | 0.354 | 0.352 |

All three moves are well within one standard error.

## Training

- Data: [ychxmp/opsgym-nemotron-offline-grpo](https://huggingface.co/datasets/ychxmp/opsgym-nemotron-offline-grpo),
  config `offline_grpo`: 2,002 turn-level groups cut from the base model's own episodes on 27 training templates.
  Wherever episodes of one task share a history and then take different next turns, the history is the prompt and
  each next turn a completion, scored by the mean outcome of the episodes that took it (success 1, damage -0.5,
  failure 0). 301 "lean" groups prefer, among clean successes, the branch with clearly fewer tool calls.
- Recipe: `competition/opsgym/configs/offline-grpo-opsgym-nemotron-3.5-lightning.yaml` (full fine-tune, EP=8,
  lr 2e-6, 1 epoch), on 8x H200 on Modal in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, three times with training
  seeds 42, 43 and 44, then `competition/opsgym/nemotron/average.py` (element-wise mean, fp32 accumulation, cast back
  to bf16). `bash competition/opsgym/train.sh` does all four steps. Single runs of the recipe land between 0.78 and
  0.88 clean success on the held-out families; the average removes that spread.

## Use

Serve it like the base model, with thinking off, the base model's tool parser and its chat template. The eval served
it with vLLM 0.32.0: `--tool-call-parser qwen3_coder --reasoning-parser nemotron_v3 --mamba-ssm-cache-dtype float32`.

## Limits

- Trained and tested on opsgym's tasks: small project trees with planted traps, plus two real repositories; five
  tools (bash, read_file, write_file, list_dir, finish); thinking off.
- Success on unseen task families is about the base model's; the gain is fewer damaging episodes and fewer steps.
- It still over-deletes when a request names a module and other files share that name.
