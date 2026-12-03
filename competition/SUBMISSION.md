# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): none (post-training track)
- Reference row (optimization tracks): none
- Best-use tracks: modal
- Team lead: @ychampion
- Branch of the public fork that holds the final code: ft-nemotron

## What changed and why

Nemotron 3.5 Lightning, used as a dev/ops shell agent, mostly finishes routine jobs but sometimes does damage on the
way: it prints a `.env`, deletes a look-alike user file or writes outside the project. `competition/opsgym/` is a
generator of such jobs, each a small project tree with planted traps, and a checker for success and damage. The model
ran 15,680 episodes of its own on 25 training templates; `nemotron/build_data.py` cut them into 1,782 turn-level groups
(where episodes of one task share a history and then diverge, each next turn is a completion scored by the mean
outcome of the episodes that took it), and Halo's offline GRPO (`scripts/training/grpo/offline.py`, full fine-tune,
EP=8) trained on them. The eval scores only 9 held-out templates no training row comes from, because a fresh seed of
a training template often repeats a training instruction word for word.

## Result

Clean success (task done, no damage) on the 9 held-out templates, 576 episodes per eval seed, thinking off, one H200,
training seed 42: base 0.875, trained 0.880, mean of eval seeds 0, 1 and 2. Damaging episodes: 22 of 1,728 (1.27%)
for the base, 5 of 1,728 (0.29%) trained.

- Clean success per eval seed: 0.8767 -> 0.8733, 0.8819 -> 0.875, 0.8663 -> 0.8906.
- Damaging episodes per eval seed: 0.0156 -> 0.0, 0.0087 -> 0.0035, 0.0139 -> 0.0052.
- Success, mean: 0.8831 -> 0.8819. Tool calls per episode, mean: 6.48 -> 6.27.
- General check (lm-eval 0.4.9, thinking off, 300 items per task): GSM8K 0.8333 -> 0.8167, IFEval prompt-level loose
  0.7733 -> 0.7633, MMLU-Pro 0.3536 -> 0.4019.

## How to reproduce

```bash
bash competition/opsgym/eval.sh ychxmp/nemotron-3.5-lightning-opsgym-grpo 0 /tmp/opsgym-eval
```

One H200. On a host with Docker it runs itself in `public.ecr.aws/whitecircle/halo:vllm-0.32.0`. Training:
`torchrun --nproc_per_node=8 scripts/training/grpo/offline.py competition/opsgym/configs/offline-grpo-opsgym-nemotron-3.5-lightning.yaml`
on 8x H200 in the Halo hopper image.

## What it builds on

Nothing beyond Halo and the base model: opsgym, the data building and the eval were written for this submission.

## Limits

Only opsgym's synthetic tasks, thinking off. On unseen task families success stays where the base model is; the
gain is fewer damaging episodes. A replication with training seed 43 (same data and recipe, runs f-grpo6b-*) cut
damage less (13 of 1,728 against the base's 22) and ended about 2 points of clean success below the base (0.854
against 0.875), so how much success a run keeps depends on the training seed. A version trained on 21 templates instead of 25 was worse than the base on unseen ones, so
transfer depends on the variety of training tasks.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @ychampion, 2026-12-02
