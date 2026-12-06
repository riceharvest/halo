"""Offline dataset preparation: tokenize, optionally pack, then save or shard the artifact beside its stamp."""

import json
import logging
import multiprocessing as mp
import os
import shutil
import uuid
from dataclasses import asdict
from typing import Any

import pyarrow as pa
import pyarrow.ipc as ipc
from datasets import Dataset, DatasetDict, load_from_disk

from halo.data.chat_render import resolve_final_turn_closers
from halo.data.pipeline.coordinated_map import (
    _PACK_BATCH_ROWS,
    _TRL_PACKERS,
    coordinated_pack,
    resolve_map_num_proc,
)
from halo.data.pipeline.text_pieces import encode_text_documents_arrow, prewarm_vocab_pieces
from halo.data.pipeline.text_rows import PACKED_TEXT_FEATURES
from halo.data.preprocessed.metadata import PreprocessedDatasetMetadata, PreprocessingConfig, is_chat_bake
from halo.data.preprocessed.shard_index import SHARD_INDEX_FILE, ShardIndex, ShardInfo, write_stamped_sidecar
from halo.data.preprocessed.tokenization import (
    _report_dropped_rows,
    resolve_label_eos_token_ids,
    tokenize_dataset,
    tokenize_vlm_dataset,
)
from halo.data.sources.paths import METADATA_FILE, eval_split_name
from halo.data.vlm_detection import carried_image_columns
from halo.model_loading.tokenizer_setup import resolve_tokenizer
from halo.runtime.ranks import get_global_world_size

logger = logging.getLogger(__name__)


def shard_dataset(
    dataset: Dataset,
    num_shards: int,
    output_dir: str,
    split_name: str = "train",
) -> ShardIndex:
    """Arrow files, the remainder distributed to the first shards; empty shards skipped."""
    total_examples = len(dataset)
    base_shard_size = total_examples // num_shards
    remainder = total_examples % num_shards

    shards = []
    start_idx = 0

    shard_dir = os.path.join(output_dir, split_name)
    os.makedirs(shard_dir, exist_ok=True)

    logger.info(f"Sharding {split_name} into {num_shards} shards...")

    for shard_id in range(num_shards):
        shard_size = base_shard_size + (1 if shard_id < remainder else 0)
        end_idx = start_idx + shard_size

        if shard_size == 0:
            continue

        shard_folder = os.path.join(shard_dir, f"shard_{shard_id:04d}")
        dataset.select(range(start_idx, end_idx)).save_to_disk(shard_folder)
        byte_size = sum(os.path.getsize(os.path.join(shard_folder, f)) for f in os.listdir(shard_folder))

        shards.append(
            ShardInfo(
                id=shard_id,
                path=f"{split_name}/shard_{shard_id:04d}",
                num_examples=shard_size,
                byte_size=byte_size,
            )
        )

        start_idx = end_idx

        if (shard_id + 1) % 10 == 0:
            logger.info(f"  Created {shard_id + 1}/{num_shards} shards")

    logger.info(f"Created {len(shards)} shards for {split_name}")

    return ShardIndex(
        split=split_name,
        num_shards=len(shards),
        total_examples=total_examples,
        shards=shards,
    )


def _warn_on_shard_count_ceiling(shard_indices: dict[str, ShardIndex], requested_shards: int) -> None:
    """Warn of the data-parallel ceiling a split with fewer rows than ``requested_shards`` sets: empty shards are
    skipped, and a rank with no shard fails its train split or has its eval gather refused."""
    ceiling = min(index.num_shards for index in shard_indices.values())
    if ceiling >= requested_shards:
        return
    per_split = ", ".join(f"{split}={index.num_shards}" for split, index in sorted(shard_indices.items()))
    logger.warning(
        "Requested --num_shards %d but a split had too few examples to fill them (%s): empty shards are "
        "skipped. This dataset can only train at data_parallel_size <= %d — above that, ranks without a "
        "shard get zero examples (train: hard failure; eval: rejected to avoid a metrics-gather hang). "
        "Lower --num_shards or raise --test_size so every split has >= the intended DP degree.",
        requested_shards,
        per_split,
        ceiling,
    )


def _reject_unconsumed_image_columns(dataset: Dataset | DatasetDict, config: PreprocessingConfig) -> None:
    """Refuse a source image column (the spellings the runtime dispatch routes on) no ``images_field`` names:
    tokenization drops every source column, so its images would vanish without a diagnostic."""
    unconsumed = sorted(carried_image_columns(dataset) - {config.images_field})
    if not unconsumed:
        return
    raise ValueError(
        f"The source dataset carries the image column(s) {unconsumed}, which this run consumes "
        f"nowhere (images_field={config.images_field!r}, is_vlm={config.is_vlm}): tokenization drops "
        f"every source column, so the images would be silently discarded and the artifact would bake "
        f"the rows' text alone. Prepare it with --is_vlm --images_field <column>, or drop the column(s)."
    )


def _resolve_baked_splits(dataset: Dataset | DatasetDict) -> tuple[Dataset | None, Dataset | None]:
    """``(train, test)``, a lone ``validation`` split baked as ``test``; any other split is left out with a warning."""
    if isinstance(dataset, Dataset):
        return dataset, None
    test_source = eval_split_name(dataset)
    unbaked = sorted(set(dataset) - {"train", test_source})
    if unbaked:
        logger.warning(f"The input's split(s) {unbaked} are not baked: the prepared dataset holds train and test only")
    if test_source not in (None, "test"):
        logger.info(f"Baking the input's {test_source!r} split as the prepared dataset's 'test' split")
    return dataset.get("train"), dataset[test_source] if test_source else None


_fused_text_state: dict[str, Any] = {}


def _fused_text_worker(task: tuple[int, int, int, str, str | None, int]) -> tuple[int, str, bool, int, int]:
    wid, start, end, prefix, direct_split_dir, num_shards = task
    state = _fused_text_state
    col = state["column"]
    tokenizer = state["tokenizer"]
    eos_id = state["eos_id"]
    max_length = state["max_length"]
    packer = state["packer"]
    schema = state["schema"]

    texts = col.slice(start, end - start).to_pylist()
    tables: list[pa.Table] = []
    had_drops = False
    kept_total = 0
    for off in range(0, len(texts), _PACK_BATCH_ROWS):
        batch = texts[off : off + _PACK_BATCH_ROWS]
        docs = [t for t in batch if isinstance(t, str) and t]
        ids_arr, kept_batch = encode_text_documents_arrow(tokenizer, docs, eos_id=eos_id)
        kept_total += kept_batch
        if kept_batch != len(batch):
            had_drops = True
            tables.clear()
        elif not had_drops and kept_batch:
            tok_tbl = pa.Table.from_arrays([ids_arr], schema=schema)
            tables.append(packer(tok_tbl, max_length))
    if had_drops:
        return wid, "", True, kept_total, 0
    out_tbl = (
        pa.concat_tables(tables)
        if tables
        else pa.Table.from_arrays(
            [pa.array([], type=pa.list_(pa.int32())), pa.array([], type=pa.list_(pa.int32()))],
            names=["input_ids", "seq_lengths"],
        )
    )
    if direct_split_dir is not None:
        filename = f"data-{wid:05d}-of-{num_shards:05d}.arrow"
        out_path = os.path.join(direct_split_dir, filename)
        with pa.OSFile(out_path, "wb") as sink, ipc.new_stream(sink, out_tbl.schema) as writer:
            writer.write_table(out_tbl)
        return wid, out_path, False, kept_total, len(out_tbl)
    shm_path = f"/dev/shm/{prefix}_{wid}.arrow"
    with pa.OSFile(shm_path, "wb") as sink, ipc.new_file(sink, out_tbl.schema) as writer:
        writer.write_table(out_tbl)
    return wid, shm_path, False, kept_total, len(out_tbl)


def _write_hf_split_sidecars(split_dir: str, shard_files: list[str]) -> Dataset:
    """Write ``dataset_info.json`` and ``state.json`` alongside parallel-written Arrow IPC stream shards."""
    with pa.memory_map(shard_files[0], "r") as mm, ipc.open_stream(mm) as reader:
        sample_schema = reader.schema
    empty = pa.Table.from_arrays([pa.array([], type=f.type) for f in sample_schema], schema=sample_schema)
    Dataset(empty).info.write_to_directory(split_dir)
    state = {
        "_data_files": [{"filename": os.path.basename(p)} for p in shard_files],
        "_fingerprint": uuid.uuid4().hex[:16],
        "_format_columns": None,
        "_format_kwargs": {},
        "_format_type": None,
        "_output_all_columns": False,
        "_split": None,
    }
    with open(os.path.join(split_dir, "state.json"), "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    return load_from_disk(split_dir)


def _try_fused_text_tokenize_and_pack(
    split_data: Dataset,
    tokenizer: Any,
    config: PreprocessingConfig,
    split: str,
    *,
    direct_output_dir: str | None = None,
) -> tuple[Dataset | None, bool]:
    num_proc = resolve_map_num_proc(config.num_proc)
    if (
        config.is_vlm
        or config.mode != "text"
        or not config.pack_sequences
        or config.tokenizer_backend != "hf"
        or config.packing_strategy not in _TRL_PACKERS
        or num_proc <= 1
        or len(split_data) == 0
        or get_global_world_size() > 1
        or getattr(split_data, "_indices", None) is not None
        or (direct_output_dir is None and not os.path.isdir("/dev/shm"))
        or "fork" not in mp.get_all_start_methods()
    ):
        return None, False
    table = split_data.data.table
    if config.text_field not in table.column_names:
        return None, False
    eos_id = tokenizer.eos_token_id if config.append_eos else None
    col = table.column(config.text_field)
    n = len(table)
    # Resolve the tokenizer's piece plan once before fork() without bloating the parent heap.
    prewarm_vocab_pieces(tokenizer, max_entries=65536)
    packer = _TRL_PACKERS[config.packing_strategy]
    num_batches = (n + _PACK_BATCH_ROWS - 1) // _PACK_BATCH_ROWS
    # Schedule larger chunks first and 1-batch tail chunks last (LPT) so dynamic dispatch balances all workers
    # down to the granularity of a single 1,000-row packing batch.
    ranges: list[tuple[int, int]] = []
    if num_batches >= num_proc * 4:
        big_chunks = num_proc * 2
        big_batches = 2
        batch_cursor = 0
        for _ in range(big_chunks):
            if batch_cursor + big_batches > num_batches:
                break
            ranges.append((batch_cursor * _PACK_BATCH_ROWS, min(n, (batch_cursor + big_batches) * _PACK_BATCH_ROWS)))
            batch_cursor += big_batches
        while batch_cursor < num_batches:
            ranges.append((batch_cursor * _PACK_BATCH_ROWS, min(n, (batch_cursor + 1) * _PACK_BATCH_ROWS)))
            batch_cursor += 1
    else:
        num_chunks = min(num_proc, num_batches)
        base_b, extra_b = divmod(num_batches, num_chunks)
        batch_cursor = 0
        for c in range(num_chunks):
            count = base_b + (1 if c < extra_b else 0)
            ranges.append((batch_cursor * _PACK_BATCH_ROWS, min(n, (batch_cursor + count) * _PACK_BATCH_ROWS)))
            batch_cursor += count
    prefix = f"halo_fused_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    direct_split_dir = os.path.join(direct_output_dir, split) if direct_output_dir is not None else None
    if direct_split_dir is not None:
        os.makedirs(direct_split_dir, exist_ok=True)
    num_shards = len(ranges)
    workers = min(num_proc, num_shards)
    tasks = [(w, start, end, prefix, direct_split_dir, num_shards) for w, (start, end) in enumerate(ranges)]
    _fused_text_state.clear()
    _fused_text_state.update(
        {
            "column": col,
            "tokenizer": tokenizer,
            "eos_id": eos_id,
            "max_length": config.max_length,
            "packer": packer,
            "schema": PACKED_TEXT_FEATURES.arrow_schema,
        }
    )
    results: list[tuple[int, str, bool, int, int]] = []
    try:
        with mp.get_context("fork").Pool(workers) as pool:
            results = sorted(pool.imap_unordered(_fused_text_worker, tasks, chunksize=1), key=lambda r: r[0])
        kept_total = sum(r[3] for r in results)
        _report_dropped_rows(
            n,
            kept_total,
            config,
            split,
            stage="tokenization",
            cause=(
                "a wrong field name (check conversation_field / text_field) or an "
                "assistant_message_template that does not match the rendered assistant turn"
            ),
            context=f"tokenization of '{split}' (rows over max_length={config.max_length})",
        )
        if any(had_drops for _, _, had_drops, _, _ in results):
            if direct_split_dir is not None and os.path.isdir(direct_split_dir):
                shutil.rmtree(direct_split_dir, ignore_errors=True)
            return None, False
        if direct_split_dir is not None:
            shard_files = [path for _, path, _, _, _ in results]
            return _write_hf_split_sidecars(direct_split_dir, shard_files), True
        tables = [ipc.open_file(pa.memory_map(shm_path, "r")).read_all() for _, shm_path, _, _, _ in results]
        return Dataset(pa.concat_tables(tables)), False
    except BaseException:
        if direct_split_dir is not None and os.path.isdir(direct_split_dir):
            shutil.rmtree(direct_split_dir, ignore_errors=True)
        raise
    finally:
        _fused_text_state.clear()
        if direct_split_dir is None:
            for _, shm_path, _, _, _ in results:
                if shm_path and os.path.exists(shm_path):
                    os.unlink(shm_path)


def _tokenize_splits(
    splits: dict[str, Dataset | None],
    tokenizer_or_processor: Any,
    config: PreprocessingConfig,
    eos_token_ids: frozenset[int] | None,
    *,
    direct_output_dir: str | None = None,
) -> tuple[dict[str, Dataset], set[str]]:
    tokenize = tokenize_vlm_dataset if config.is_vlm else tokenize_dataset
    tokenized: dict[str, Dataset] = {}
    direct_saved: set[str] = set()
    for split, split_data in splits.items():
        if split_data is None:
            continue
        fused, wrote_direct = _try_fused_text_tokenize_and_pack(
            split_data, tokenizer_or_processor, config, split, direct_output_dir=direct_output_dir
        )
        if fused is not None:
            tokenized[split] = fused
            if wrote_direct:
                direct_saved.add(split)
            continue
        rows = tokenize(split_data, tokenizer_or_processor, config, split, eos_token_ids=eos_token_ids)
        if config.pack_sequences:
            rows = coordinated_pack(
                rows,
                seq_length=config.max_length,
                strategy=config.packing_strategy,
                split=split,
                num_proc=resolve_map_num_proc(config.num_proc),
            )
        tokenized[split] = rows
    return tokenized, direct_saved


def _has_pixel_values(tokenized: dict[str, Dataset], config: PreprocessingConfig) -> bool:
    """Warns when a VLM bake stored no pixels."""
    train = tokenized.get("train")
    if not config.is_vlm or train is None:
        return False
    # The VLM schema is uniform (vision columns exist as nulls), so presence proves nothing; count non-nulls via Arrow.
    has_pixels = "pixel_values" in train.column_names and train.data.column("pixel_values").null_count < len(train)
    if not has_pixels:
        # Legitimate for a text-only corpus, but also what a dropped images column looks like; training reads is_vlm.
        logger.warning(
            "VLM preprocessing produced NO pixel_values: every row baked text only, while the "
            "artifact is stamped is_vlm=True. If the images live in a separate column, name it "
            "with --images_field; if they are embedded in the conversation, check "
            "conversation_field."
        )
    return has_pixels


def _write_artifact(
    splits: dict[str, Dataset],
    metadata: PreprocessedDatasetMetadata,
    config: PreprocessingConfig,
    output_dir: str,
    *,
    direct_saved: set[str] | None = None,
) -> dict[str, ShardIndex] | None:
    """Save the splits, sharded at ``num_shards > 1``, then the stamp; returns a sharded artifact's shard indices."""
    os.makedirs(output_dir, exist_ok=True)
    shard_indices = None
    if config.num_shards > 1:
        # Test shards like train: a rank with no eval shard would hang gather_for_metrics.
        shard_indices = {}
        for split, split_data in splits.items():
            index = shard_dataset(split_data, config.num_shards, output_dir, split)
            shard_indices[split] = index
            write_stamped_sidecar(os.path.join(output_dir, split, SHARD_INDEX_FILE), index)
        _warn_on_shard_count_ceiling(shard_indices, config.num_shards)
    elif direct_saved:
        for split, ds in splits.items():
            if split not in direct_saved:
                ds.save_to_disk(os.path.join(output_dir, split))
        with open(os.path.join(output_dir, "dataset_dict.json"), "w", encoding="utf-8") as f:
            json.dump({"splits": list(splits)}, f)
    else:
        # No shard index: every rank loads the whole dataset and its DataLoader splits by DP rank, at any DP size.
        DatasetDict(splits).save_to_disk(output_dir)

    write_stamped_sidecar(os.path.join(output_dir, METADATA_FILE), metadata)
    logger.info(f"Saved metadata to {os.path.join(output_dir, METADATA_FILE)}")
    return shard_indices


def preprocess_dataset(
    dataset: Dataset | DatasetDict,
    tokenizer_or_processor: Any,
    config: PreprocessingConfig,
    output_dir: str | None = None,
) -> dict[str, Any]:
    """Returns the baked ``train``/``test`` splits, ``metadata`` and, when sharded, ``shard_indices``."""
    _reject_unconsumed_image_columns(dataset, config)
    train_data, test_data = _resolve_baked_splits(dataset)

    # Before tokenizing: training rejects a sharded dataset without a test split; an unsharded one gets a placeholder.
    if output_dir is not None and config.num_shards > 1 and test_data is None:
        raise ValueError(
            f"num_shards={config.num_shards} writes a sharded dataset, which training refuses without a "
            f"'test' split, and this input has none. Cut one with --test_size, or keep --num_shards at 1 "
            f"for an unsharded dataset, which trains with a placeholder test split taken from train."
        )

    # The VLM tokenization takes the processor itself; the metadata needs the tokenizer it wraps.
    tokenizer = resolve_tokenizer(tokenizer_or_processor) if config.is_vlm else tokenizer_or_processor
    # Before any tokenization pass: the set reads the model config, and an unreadable one would surface only later.
    eos_token_ids = (
        resolve_label_eos_token_ids(config, tokenizer) if is_chat_bake(config.mode, config.is_vlm) else None
    )
    splits = {"train": train_data, "test": test_data}
    direct_out = output_dir if (output_dir is not None and config.num_shards <= 1) else None
    tokenized, direct_saved = _tokenize_splits(
        splits, tokenizer_or_processor, config, eos_token_ids, direct_output_dir=direct_out
    )
    metadata = PreprocessedDatasetMetadata(
        model_name=config.model_name_or_path,
        tokenizer_vocab_size=len(tokenizer),
        # The processor's for a VLM bake: it renders with a template of its own.
        rendered_chat_template=tokenizer_or_processor.chat_template if config.mode == "chat" else None,
        eos_token_ids=sorted(eos_token_ids) if eos_token_ids is not None else None,
        final_turn_closer_ids=(
            resolve_final_turn_closers(tokenizer, eos_token_ids, template_owner=tokenizer_or_processor)
            if eos_token_ids is not None
            else None
        ),
        max_length=config.max_length,
        packed=config.pack_sequences,
        packing_strategy=config.packing_strategy if config.pack_sequences else None,
        train_on_completions_only=config.train_on_completions_only,
        is_vlm=config.is_vlm,
        has_pixel_values=_has_pixel_values(tokenized, config),
        num_shards=config.num_shards,
        total_train_examples=len(tokenized.get("train", [])),
        total_test_examples=len(tokenized.get("test", [])),
        config=asdict(config),
    )
    result = {**tokenized, "metadata": metadata}
    if output_dir is not None:
        shard_indices = _write_artifact(tokenized, metadata, config, output_dir, direct_saved=direct_saved)
        if shard_indices is not None:
            result["shard_indices"] = shard_indices
    return result
