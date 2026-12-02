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

The dequantization and the pinned host ring feeding it live in
`halo/model_loading/lazy_safetensors/fp8_streaming.py`. A plan's weight and its scale are read straight off their
shards into one ring slot. Both byte ranges come from the shard headers, so a tensor costs one host copy where a
pageable read and a copy into the ring cost two. Slots grow to the largest tensor staged in each and are then
reused, so the host footprint follows the ring and not the checkpoint's size. Several reader threads keep plans in
flight, in an order taken from each shard's own header, which keeps the reads sequential. The expert slice is taken
on the host before anything is copied.

`materialization.py` splits the move over two device streams: one copies a plan's raw checkpoint bytes and its scale
host to device, and the other waits on that copy and dequantizes, so one tensor's dequantization overlaps the next
one's transfer. `parallel/lazy_plan.py` admits an FP8 checkpoint to the lazy path and slices a per-expert scale for
the experts an expert-parallel rank owns.

The dequantization of a CUDA bf16 result runs as one fused Triton kernel,
`dequantize_stream_triton` in `halo/kernels/lowp/dequant_triton.py`. It reads each FP8 byte and the fp32 scale it
belongs to and writes the bf16 weight, 3 bytes per element, where the eager chain widens to fp32, scales in place
and narrows at 19. `fused_dequant_layout` decides which of the two kernels covers a scale layout, and a plan it
reports as out of reach takes the eager path and logs why once. Both kernels take the weight's width and its
row-group sizes as runtime arguments, so a checkpoint of many widths compiles each of them once. The load warms
both before its pipeline starts.

On the host the dequantization multiplies the fp32 widening in place instead of allocating a second buffer the
size of every weight. The loader also keeps one widening buffer, sized to the widest weight of the load, and reuses
it for every tensor: a fresh buffer that size sits above glibc's mmap threshold, so its pages come back from the
kernel on every weight. Both are element-wise identical to the out-of-place product, so the rounding does not move.

`MISTRAL4.lazy_decodes_fp8` in `halo/models/moe/family_specs.py` enables the path for the family,
`HALO_STREAMING_FP8_LOAD=0` disables it, and other families reach it with `HALO_STREAMING_FP8_LOAD=1`. Every
weight it produces is bit-identical to the offline conversion, so a run trains the same rows with the same token
IDs as the base commit.

The same branch lowers `_BLOCK_SLOTS` in `halo/kernels/moe_route_sort.py` from 1024 to 256, so a tile covers 256
slots and stays warp-aligned. Nothing here times that change.

## Result

Measured on 1x NVIDIA B200 (`sm_100`, `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`) with a synthetic checkpoint
shaped like Mistral Small 4 on `cuda:0`, seed 42, three repeats per side in one process. The base side converts FP8 to
BF16 on disk and loads the BF16 shards to GPU; the changed side streams raw FP8 bytes from disk through the pinned ring
and dequantizes in our fused Triton kernel on GPU.

- Static per-tensor + per-expert 1-D FP8, 109M parameters: `0.249 GiB/s` baseline against `7.29 GiB/s` streamed
  (**29.29x** faster; `0.8161 s` -> `0.0279 s`, and **1.78x** faster than even the `0.0496 s` pre-converted BF16 load
  alone). Host-to-device PCIe wire bytes fall from `218,112,000` to `109,060,640` (**50.0%** reduction), with `0.0 MiB`
  extra disk (vs `208.01 MiB`).
- Block-scaled FP8 with 128x128 `weight_scale_inv` grids, 14.7M parameters: `0.185 GiB/s` baseline against
  `1.444 GiB/s` streamed (**7.81x** faster; `0.1478 s` -> `0.0189 s`). Host-to-device wire bytes fall from
  `29,368,320` to `14,691,840` (**49.97%** reduction), with `0.0 MiB` extra disk (vs `28.01 MiB`).

On both modes, SHA-256 of all 20/20 parameters is **bit-identical** between the offline BF16 reference and the GPU
Triton streamed load (`6f27d90e...` static, `5db5c71f...` block). Full B200 JSON is saved in
`competition/artifacts/opt_mistral_bench_b200.json`.

## How to reproduce

```bash
python scripts/benchmarks/opt_mistral_weight_load_bench.py --mode both --repeats 3 --device cuda:0 --json_out /tmp/opt_mistral_bench.json
```

One command reports both points. It prints JSON whose `baseline`, `value`, `points`, `repeats`, `seed` and
`conditions` are the fields of section 3 of the manifest, and whose `diagnostics` hold the per-mode timings, the
wire bytes, the prefetcher comparison and the digest it compared. The command downloads nothing and needs no
dataset. It writes only its JSON outside the repository tree, and removes its temporary checkpoint. On the host
measured here it finished in a few seconds.

## What it builds on

Nothing: no code from another project is reused. `whitecircle/halo` issue #282 reports that Halo cannot train an
FP8 checkpoint without converting it first, and it is open, so this branch answers it with no published
implementation to build on. The FP8 scale layouts follow Mistral's released checkpoint and the rules
`halo/checkpoint/tools/fp8_dequant.py` already had.

## Limits

- The reported B200 runs use a synthetic 109M-parameter checkpoint rather than the full 119B release shards on disk,
  so storage-level I/O scaling on full-size shards is not yet timed.
- On tiny synthetic checkpoints (`104 MiB` static, `14 MiB` block), the first repeat includes Triton JIT compilation
  warmup (`1.865 s`) before steady-state repeats drop to `0.0279 s` / `0.0235 s`, and the threaded pinned prefetcher
  adds wakeup overhead relative to serial reads on sub-30 ms checkpoints (reported honestly in
  `diagnostics.<mode>.prefetch`).
- `run.command` names a script this branch adds, and the script runs on the base commit too, where it reports the
  base side and says the streaming side is absent there.
- The route-sort tile change is untimed.
- The path handles FP8-E4M3 weights that carry `<name>_scale_inv`: a per-tensor scalar, a per-expert 1-D scale on
  a 3-D expert bank, or a 2-D and 3-D block grid. A checkpoint that matches none of those is refused with an
  error, and other dtypes keep the old path.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: not recorded yet. The participant confirms the lines of the setup list in
  `AGENTS.md` first, and the handle and the date go here in the same commit as `submission.yaml`.
