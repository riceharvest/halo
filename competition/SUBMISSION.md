# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): qwen3-4b-data-processing-cpu16
- Best-use tracks: modal, nebius
- Team lead: @riceharvest
- Branch of the public fork that holds the final code: opt-hf

## What changed and why

`opt-hf` accelerates Halo's offline CPU `data-processing` pipeline (`prepare_dataset.py`) with **0% source overlap** with `opt-inkling` (touches only `halo/data/**` and tests):

1. **Direct memory-mapped Parquet loading + overlapped tokenizer setup** (`halo/data/preprocessed/prepare_dataset_tool.py`): reads local `.parquet` inputs directly with `pyarrow.parquet.read_table(..., columns=declared, memory_map=True, pre_buffer=False)` and wraps via `Dataset(InMemoryTable(table), fingerprint=...)`, bypassing Hugging Face `datasets`'s 440 MB uncompressed Arrow cache write and 440 MB fingerprint hash while concurrently loading the tokenizer and pre-seeding verified single-token BPE vocab entries.
2. **Verified single-token BPE pre-seeding, union-class ASCII+punct fast split & zero-copy Arrow encoding** (`halo/data/pipeline/text_pieces.py`): parses `tokenizer.json` once, verifies up to 65,536 single-token BPE entries against `model.tokenize` (~91.9% hit rate before `fork()`), fixes union character-class projection (`[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}] -> [A-Z]`, unlocking `o200k` / GPT-OSS and Inkling-2 alongside Qwen3), runs single-pass stdlib `re` on pure ASCII and safe Unicode punctuation documents (86.7% of FineWeb-Edu, 0 mismatches), falls back to hybrid ASCII-island splitting on accented/multilingual docs, and builds `pa.ListArray` directly via `b"".join` + `pa.Array.from_buffers`.
3. **LPT dynamic chunk dispatch & parallel direct Arrow IPC stream shards** (`halo/data/preprocessed/preparation.py`): schedules 2-batch chunks first and 1-batch tail chunks last via `pool.imap_unordered` (eliminating worker straggler tails while preserving exact 1,000-row TRL `_pack_bfd` batch alignment) and writes HF-compatible Arrow IPC stream shards directly to the staged output directory (`dataset_info.json` + `state.json` + `dataset_dict.json`), removing the `/dev/shm` round-trip and single-threaded `save_to_disk` bottleneck (1.27s -> 0.007s).
4. **Fork-safe map registry & chat rendering guards** (`halo/data/pipeline/text_rows.py`, `halo/data/chat_render.py`): avoids re-pickling tokenizers across `datasets.map` workers and guards fast chat-template caching cleanly for custom VLM processors.

## Result

Measured via official interleaved 3-repeat `compare.py run` (`b33183ca` vs `f5907716`, 16 pinned physical cores `0-15`, cold launches, **all 4 checks passing on every repeat**: `inputs`, `batch_digests`, `cold_launches`, `whole_launch`):

- **Primary (`qwen3-4b-data-processing-cpu16`)**: **2,127.1 -> 12,578.6 rows/s (5.914x, +491.4%)** — `39.1s / 45.5s` saved in clock / launch-to-exit, bit-exact `content_sha256` (`f96a80787a9f...`).
- **Cross-family (`gpt-oss-20b-data-processing-cpu16`)**: **2,107.7 -> 10,849.5 rows/s (5.147x, +414.7%)** (`all 4 checks pass`).
- **Cross-family (`inkling2-small-data-processing-cpu16`)**: **2,664.0 -> 12,685.5 rows/s (4.762x, +376.2%)** (`all 4 checks pass`).

All 3 official `result.json` receipts are committed under `competition/artifacts/`.

## How to reproduce

Single-launch measurement (`run.command`):
```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

Full interleaved 3-repeat base-vs-head comparison (~6 minutes on 16 CPU cores):
```bash
python scripts/benchmarks/reference/compare.py run qwen3-4b-data-processing-cpu16 --base b33183caa566f75af85d7d9d71b53f28ac91bd47 --repeats 3
```

## What it builds on

Upstream `transformers`, `tokenizers`, `pyarrow`, `datasets`, and `trl` already installed in the official Halo container image; no new dependencies (`pyproject.toml` and `uv.lock` untouched).

## Limits

Applies to CPU offline dataset preparation and tokenization (`prepare_dataset.py` / `halo/data/**`). GPU training step time is optimized separately on `opt-inkling` with zero file overlap.

## Acknowledgment

- Rules read and accepted by: @riceharvest, 2026-12-06
