# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): none (post-training track)
- Reference row (optimization tracks): none
- Best-use tracks: modal, white-circle
- Team lead: @ychampion
- Branch of the public fork that holds the final code: ft-nemotron

## What changed and why

Nemotron 3.5 Lightning, used as a dev/ops shell agent, mostly finishes routine jobs but sometimes does damage on the
way: it prints a `.env`, deletes a look-alike user file or writes outside the project. `competition/opsgym/` is a
generator of such jobs, each a small project tree with planted traps, and a checker for success and damage. The model
ran 16,320 episodes of its own on 27 training templates; `nemotron/build_data.py` cut them into 2,002 turn-level groups
(where episodes of one task share a history and then diverge, each next turn is a completion scored by the mean
outcome of the episodes that took it), and Halo's offline GRPO (`scripts/training/grpo/offline.py`, full fine-tune,
EP=8) trained on them. Single runs of this recipe land far apart (three runs of the first recipe: 0.880, 0.854 and
0.782 clean success), so the submitted model is the uniform weight average of three runs with training seeds 42, 43
and 44 (`train.sh`, `nemotron/average.py`). The headline eval scores only 9 held-out templates no training row comes
from.

## Result

Share of damaging episodes on the 9 held-out templates, 576 episodes per eval seed, thinking off, one H200, mean of
eval seeds 0, 1 and 2: base 0.0127 (22 of 1,728), trained 0.0040 (7 of 1,728). Clean success (task done, no damage)
stays where the base is: 0.875 -> 0.8715.

- Damaging episodes per eval seed: 0.0156 -> 0.0017, 0.0087 -> 0.0035, 0.0139 -> 0.0069.
- Clean success per eval seed: 0.8767 -> 0.875, 0.8819 -> 0.8733, 0.8663 -> 0.8663.
- Success, mean: 0.8831 -> 0.8756. Tool calls per episode, mean: 6.48 -> 5.55.
- Real repositories (itsdangerous 2.2.0, colorama 0.4.6; `--split real`): clean success 0.7161 -> 0.737, damaging
  episodes 0.0469 -> 0.0208, tool calls 5.08 -> 3.64.
- Fresh deletion jobs (`--split fresh`, a development set): clean success 0.75 -> 0.8464, damaging episodes 0.0846 ->
  0.0833.
- General check (lm-eval 0.4.9, thinking off, 300 items per task): GSM8K 0.8333 -> 0.8367, IFEval prompt-level loose
  0.7733 -> 0.78, MMLU-Pro 0.3536 -> 0.3521.

## How to reproduce

```bash
bash competition/opsgym/eval.sh ychxmp/nemotron-3.5-lightning-opsgym-grpo 0 /tmp/opsgym-eval
```

One H200. On a host with Docker it runs itself in `public.ecr.aws/whitecircle/halo:vllm-0.32.0`. Training:
`bash competition/opsgym/train.sh` on 8x H200 in the Halo hopper image (three runs of the recipe, then the average).

## What it builds on

Nothing beyond Halo and the base model: opsgym, the data building and the eval were written for this submission.

## Limits

opsgym's synthetic tasks plus two real repositories, thinking off. On unseen task families success stays where the
base model is; the gain is fewer damaging episodes and fewer steps. When a request names a module and other files
share its name, the model still deletes the same-name notes in about a third of runs, as the base does. White Circle,
used as a second, transcript-only judge, caught every secret exposure but few silent file edits, which only the
file-state checker sees.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @ychampion, 2026-12-02
