# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `opt-mistral`
- Model: `mistralai/Mistral-Small-4-119B-2603`
- Category (optimization tracks): `weight-sync`
- Reference row (optimization tracks): none. The kit has no row for weight loading, so `run.command` is a command of our own.
- Best-use tracks: none
- Team lead: @riceharvest
- Branch of the public fork that holds the final code: `opt-mistral`

## What changed and why

Mistral Small 4 ships as FP8-E4M3, and Halo could only train it after converting the whole release to BF16 on
disk, which took 19 minutes and about 450 GiB of free space. This branch dequantizes each weight while it
reads it from the shards and writes nothing to disk.

The dequantization and a one-deep pinned-memory prefetcher live in
`halo/model_loading/lazy_safetensors/fp8_streaming.py`. `materialization.py` runs the pinned read, the
asynchronous host-to-device copy and the device-side dequantization as a pipeline, and `parallel/lazy_plan.py`
admits an FP8 checkpoint to the lazy path and slices a per-expert scale for the experts an expert-parallel rank
owns. `MISTRAL4.lazy_decodes_fp8` in `halo/models/moe/family_specs.py` enables the path for the family,
`HALO_STREAMING_FP8_LOAD=0` disables it, and other families reach it with `HALO_STREAMING_FP8_LOAD=1`. Every
weight it produces is bit-identical to the offline conversion, so a run trains the same rows with the same
token IDs as the base commit.

The dequantization multiplies the fp32 widening in place instead of allocating a second buffer the size of
every weight, and the loader keeps one widening buffer, sized to the widest weight of the load, and reuses it
for every tensor: a fresh buffer that size sits above glibc's mmap threshold, so its pages come back from the
kernel on every weight. Both are element-wise identical to the out-of-place product, so the rounding does not move.

The same branch lowers `_BLOCK_SLOTS` in `halo/kernels/moe_route_sort.py` from 1024 to 256, so a tile covers 256
slots and stays warp-aligned. Nothing here times that change.

## Result

Measured on a CPU-only host with a synthetic checkpoint shaped like Mistral Small 4, seed 42, three repeats.
The base side converts to BF16 on disk and then loads the BF16 shards; the changed side streams from the FP8
shards.

- Static per-tensor FP8, 109M parameters: 0.225 GiB/s of BF16 weights against 0.240 GiB/s, 1.07 times the
  throughput. The base side writes 208 MiB of converted shards and the changed side writes none.
- Block-scaled FP8 with 128x128 blocks, 14.7M parameters: 0.254 GiB/s against 0.406 GiB/s, 1.60 times.

On both, SHA-256 of all 20 parameters matches between the two sides on every repeat.

These numbers predate the in-place and reused-buffer dequantization described above, which only raises the
changed side and leaves the base side untouched; they were not measured again because the host they came from
was shared with other work at the time. Every field is therefore a floor on the changed side, never a ceiling.

There is no GPU number yet, and `run.hardware` in the manifest is empty for that reason.

## How to reproduce

```bash
python scripts/benchmarks/opt_mistral_weight_load_bench.py --mode both --repeats 3 --json_out /tmp/opt_mistral_bench.json
```

One command reports both points: it prints JSON whose `baseline`, `value`, `points`, `repeats`, `seed` and
`conditions` are the fields of section 3 of the manifest, and whose `diagnostics` hold the per-mode timings and
the digest it compared. The command downloads nothing, needs no dataset, writes only its JSON outside the
repository tree and removes its temporary checkpoint. On the host measured here it finished in a few seconds.
On a GPU host it also times the pinned prefetcher against the same load with the prefetch off, and reports
that as `diagnostics.<mode>.prefetch`; without a CUDA device it says why it skipped and still reports both
points.

## What it builds on

Nothing. The FP8 scale layouts follow Mistral's released checkpoint and the conversion rules Halo's
`halo/checkpoint/tools/fp8_dequant.py` already had.

## Limits

- The reported runs use a synthetic 109M-parameter checkpoint, so they say nothing about how the real shards
  load from a disk.
- The host that measured these has no GPU. `AsyncPinnedPrefetcher`, the pinned host staging and the overlap on a
  copy stream are exercised only by reading the code, since no run on this host reached them.
- `run.command` names a script this branch adds, so it does not exist on the base commit and it cannot be run
  there at all. The script measures both sides itself in one process: its base side is the offline conversion
  and the BF16 load, which the base commit also has, and it refuses to report unless the digests match.
- The route-sort tile change is untimed.
- The path handles FP8-E4M3 weights that carry `<name>_scale_inv`: a per-tensor scalar, a per-expert 1-D scale on
  a 3-D expert bank, or a 2-D and 3-D block grid. An FP8 checkpoint that matches none of those is refused with
  an error, and other dtypes keep the old path.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: not recorded yet. The participant confirms the lines of the setup list in
  `AGENTS.md` first, and the handle and the date go here in the same commit as `submission.yaml`.
