# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): nemotron-3.5-lightning-tokenization-cpu16
- Best-use tracks: none
- Team lead: @ychampion
- Branch of the public fork that holds the final code: opt-nemotron-tokenization

## What changed and why

Halo's raw-text (pretraining) bake called the tokenizer once per document in its map, then ran a second pass over
the whole dataset to filter out the rejection rows the map had emitted. The text map is now batched
(`build_text_batch_processor` in `halo/data/pipeline/text_rows.py`): one encoder call per batch, through the new
`encode_texts` in `halo/model_loading/tokenizer_backend.py`, which is one bulk call under the gigatoken backend and
one batched call under the HF backend. A rejected document (non-string, empty, or no ids) is dropped inside the map,
so `halo/data/preprocessed/tokenization.py` no longer runs the filter pass for text mode. A packed artifact no
longer builds an `attention_mask` that the packer would drop unread. The token ids are unchanged: the kit's
`batch_digests` check passes on every repeat.

## Result

Text tokens per second over the kit's pinned FineWeb-Edu sample, on 16 pinned CPUs, no GPU: 1,525,184.0 on the base
commit, 2,279,753.3 with the change, 5 interleaved repeats per side with one discarded warm-up launch each, no seed
(nothing is sampled). The row has one point, the whole sample, and it is the headline. Every check passed on every
repeat: inputs, batch_digests, cold_launches.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-tokenization-cpu16
```

CPU only, no GPU: measured on 16 pinned vCPUs of a Maritime cloud VM. One launch takes about 2 minutes. The full
comparison is `compare.py run nemotron-3.5-lightning-tokenization-cpu16 --base <base_commit>`, then
`compare.py report`; its log and `result.json` are under `competition/results/`.

## What it builds on

Nothing outside Halo. The gigatoken backend's bulk encoder is Halo's existing optional dependency.

## Limits

It speeds up only the raw-text (`mode: text`) bake that runs before training. Chat, completion and VLM rows keep the
per-row map. No GPU step changes, so a training run gains only the time its data bake took. Measured on CPU only.
The data-processing row on the same commit, the whole bake, gave 1.470x.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @ychampion, 2026-12-02
