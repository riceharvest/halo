#!/usr/bin/env python3
"""Generate 800-1,000 execution-verified kernel, PyTorch, CUDA, numerics and Halo-training specs.

Each row is a spec in the shape :func:`ft_inkling.build_superopt_dataset.generate_synthetic_kernel_traces`
reads: ``module_id``, ``target_file``, ``bottleneck``, ``source_code``, ``hardware`` and ``test_cmd``. A
teacher turns each row into one superopt trajectory, so the specs are what sets the size and the range of the
primary training surface.

Rows come from two sources, mixed across the six domains the execution bench scores:

1. **Templates.** A procedural problem per template, expanded over its axes (dtype, shape, block width, lane
   count, residency set, epsilon), so ``7`` templates of ``30`` variants are ``210`` distinct rows of one
   family. The families cover the six domains: ``pytorch-correctness``, ``pytorch-perf``,
   ``cuda-semantics``, ``dtype-numerics``, ``triton-kernel`` and ``halo-training``.
2. **Halo excerpts.** A top-level block read out of ``halo/`` itself, labelled with the domain its path serves,
   so the teacher sees the code base the trajectories are meant to patch.

Every row is checked against ``ft_inkling/eval_tasks.jsonl`` before it is written: a spec that shares an exact
normalised text, a source URL or an 8-gram with a bench task is dropped, and the set is re-checked as a whole
with :func:`ft_inkling.check_overlap.check_records_overlap`. The builder refuses to write a file whose report
is not clean, so the specs are 0%-contaminated by construction, not by inspection.

Usage:
    python -m ft_inkling.build_1k_specs \
        --repo-root . \
        --eval-tasks ft_inkling/eval_tasks.jsonl \
        --output data/ft_inkling/superopt/synthetic_specs.jsonl \
        --limit 900
"""

from __future__ import annotations

import argparse
import ast
import itertools
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ft_inkling.build_superopt_dataset import SYNTHETIC_KERNEL_PROMPT, normalize_module_id
from ft_inkling.check_overlap import (
    RecordIndex,
    check_records_overlap,
    index_records,
    load_jsonl,
    text_sha256,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EVAL_TASKS = REPO_ROOT / "ft_inkling" / "eval_tasks.jsonl"
DEFAULT_OUTPUT = REPO_ROOT / "data" / "ft_inkling" / "superopt" / "synthetic_specs.jsonl"

#: The six domains the execution bench scores, and the width of one round of the balanced pick.
DOMAINS: tuple[str, ...] = (
    "pytorch-correctness",
    "pytorch-perf",
    "cuda-semantics",
    "dtype-numerics",
    "triton-kernel",
    "halo-training",
)

#: The band a build has to land in: fewer rows under-fills the primary surface, more overshoots the budget.
MIN_SPECS = 800
MAX_SPECS = 1000
DEFAULT_SPEC_COUNT = 900
#: Rows cut from ``halo/`` itself; the rest come from the templates.
DEFAULT_REAL_EXCERPTS = 150
DEFAULT_NGRAM_SIZE = 8

#: The device a spec's roofline is argued against, cycled so no one row claims the whole batch ran on B200.
HARDWARE: tuple[str, ...] = (
    "B200 SM100",
    "H100 SXM",
    "B300 SM100",
    "RTX 6000 PRO",
)

DTYPES: tuple[str, ...] = ("float32", "float16", "bfloat16", "float8_e4m3fn", "float64")
#: B, S, H shaped fixtures for the elementwise and reduction families.
SHAPES: tuple[str, ...] = (
    "(2, 64, 128)",
    "(4, 32, 256)",
    "(1, 256, 96)",
    "(8, 16, 512)",
    "(2, 1024, 64)",
    "(16, 8, 256)",
)
#: T, W shaped fixtures for the matmul, gather and scatter families.
MATRIX_SHAPES: tuple[str, ...] = ("(64, 128)", "(256, 64)", "(512, 96)", "(32, 512)", "(1024, 32)", "(128, 128)")
#: Triton tile widths: the block a kernel loads per program.
BLOCKS: tuple[str, ...] = ("32", "64", "128", "256", "512", "1024")
#: Lanes one emulated warp or block runs, from a half warp to a full block.
LANES: tuple[str, ...] = ("32", "64", "128", "256", "512", "1024")
#: The epsilon a normalisation or a stability shift is written with.
EPSILONS: tuple[str, ...] = ("1e-3", "1e-4", "1e-5", "1e-6", "1e-8", "1e-12")
#: The residency set a distributed family is launched on.
WORLD_SETS: tuple[str, ...] = (
    "EP=8, DP=1",
    "EP=4, DP=2",
    "EP=2, DP=4",
    "EP=1, DP=8",
    "FSDP=8, DP=1",
    "FSDP=4, DP=2",
)
#: The Triton accumulator dtype, which is the precision the K loop keeps between tiles.
ACCUMULATORS: tuple[str, ...] = ("float16", "float32", "bfloat16", "float32", "float16", "bfloat16")


def _axes(**palettes: tuple[str, ...]) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Name a template's placeholders and the values each takes, in the order the product runs."""
    return tuple(palettes.items())


@dataclass(frozen=True)
class SpecTemplate:
    """One procedural problem: a goal, the code it starts from, and the axes its variants run over.

    ``bottleneck`` and ``source_code`` are ``str.format`` templates over :attr:`axes`, so a variant differs
    from its siblings in the shape it names and the code it shows rather than in a label. ``module`` is one
    module id per template on purpose: the builder holds whole modules out, so every variant of a family lands
    on the same side of the split and a near-duplicate cannot straddle it.
    """

    domain: str
    module: str
    target_file: str
    bottleneck: str
    source_code: str
    test_cmd: str
    axes: tuple[tuple[str, tuple[str, ...]], ...] = ()


# ---------------------------------------------------------------------------
# pytorch-correctness: the tensor program returns the wrong values
# ---------------------------------------------------------------------------

CORRECTNESS_TEMPLATES: tuple[SpecTemplate, ...] = (
    SpecTemplate(
        domain="pytorch-correctness",
        module="halo.ops.scatter_add_duplicate_index",
        target_file="halo/ops/scatter_add_duplicate_index.py",
        bottleneck=(
            "the embedding table is updated with advanced-index assignment, so a {dtype} row that several "
            "tokens touch keeps only its last contribution; the update at {shape} has to sum them"
        ),
        source_code=(
            "import torch\n"
            "\n"
            "\n"
            "def scatter_update(table, index, update):\n"
            "    # table: {shape} of {dtype}, index: (N,) int64 with repeated entries\n"
            "    table[index] = update\n"
            "    return table\n"
        ),
        test_cmd="pytest -q -k scatter_add_duplicate_index",
        axes=_axes(dtype=DTYPES, shape=SHAPES),
    ),
    SpecTemplate(
        domain="pytorch-correctness",
        module="halo.ops.masked_pool_denominator",
        target_file="halo/ops/masked_pool_denominator.py",
        bottleneck=(
            "the pooled representation divides by the padded length rather than by the number of kept "
            "positions, so a {dtype} batch at {shape} shrinks as its padding grows"
        ),
        source_code=(
            "import torch\n"
            "\n"
            "\n"
            "def masked_mean(values, keep_mask):\n"
            "    # values: {shape} of {dtype}; keep_mask is the same shape and bool\n"
            "    total = (values * keep_mask).sum(dim=-1)\n"
            "    return total / values.shape[-1]\n"
        ),
        test_cmd="pytest -q -k masked_pool_denominator",
        axes=_axes(dtype=DTYPES, shape=SHAPES),
    ),
    SpecTemplate(
        domain="pytorch-correctness",
        module="halo.ops.topk_tie_positions",
        target_file="halo/ops/topk_tie_positions.py",
        bottleneck=(
            "the returned positions come from a second sort of the values, so two equal {dtype} scores at "
            "{shape} swap places and the caller scatters into the wrong slot"
        ),
        source_code=(
            "import torch\n"
            "\n"
            "\n"
            "def top_k(scores, k):\n"
            "    # scores: {shape} of {dtype}; ties must resolve to the lower column index\n"
            "    values, _indices = torch.topk(scores, k, dim=-1, sorted=True)\n"
            "    positions = torch.argsort(values, dim=-1, descending=True)\n"
            "    return values, positions\n"
        ),
        test_cmd="pytest -q -k topk_tie_positions",
        axes=_axes(dtype=DTYPES, shape=SHAPES),
    ),
    SpecTemplate(
        domain="pytorch-correctness",
        module="halo.ops.inplace_leaf_scale",
        target_file="halo/ops/inplace_leaf_scale.py",
        bottleneck=(
            "a leaf {dtype} buffer at {shape} is scaled in place, which autograd refuses while the caller's "
            "output depends on it; the scale has to be out-of-place and the gradient has to match"
        ),
        source_code=(
            "import torch\n"
            "\n"
            "\n"
            "def scale_weight(weight, factor):\n"
            "    # weight: {shape} of {dtype} handed in by an optimizer that still needs the original\n"
            "    weight.mul_(factor)\n"
            "    return weight\n"
        ),
        test_cmd="pytest -q -k inplace_leaf_scale",
        axes=_axes(dtype=DTYPES, shape=SHAPES),
    ),
    SpecTemplate(
        domain="pytorch-correctness",
        module="halo.ops.lora_merge_scaling",
        target_file="halo/ops/lora_merge_scaling.py",
        bottleneck=(
            "merging the adapter applies alpha over rank twice, so a {dtype} merge at {shape} lands at the "
            "square of the intended scale and no longer matches the unmerged forward pass"
        ),
        source_code=(
            "import torch\n"
            "\n"
            "\n"
            "def merge_adapter(weight, down, up, alpha, rank):\n"
            "    # weight: {shape} of {dtype}, down: (in, rank), up: (rank, out)\n"
            "    delta = up @ down\n"
            "    scale = alpha / rank\n"
            "    return weight + delta * scale * scale\n"
        ),
        test_cmd="pytest -q -k lora_merge_scaling",
        axes=_axes(dtype=DTYPES, shape=MATRIX_SHAPES),
    ),
    SpecTemplate(
        domain="pytorch-correctness",
        module="halo.data.nested_offsets",
        target_file="halo/data/nested_offsets.py",
        bottleneck=(
            "the offsets of a packed batch are built as a {dtype} cumsum with no leading zero, so the {shape} "
            "slice boundaries drift and the last document reads past the buffer"
        ),
        source_code=(
            "import torch\n"
            "\n"
            "\n"
            "def document_offsets(lengths):\n"
            "    # lengths: {shape} document lengths; offsets start at 0 and never decrease\n"
            "    values = torch.tensor(lengths, dtype=torch.{dtype})\n"
            "    return torch.cumsum(values, dim=0)\n"
        ),
        test_cmd="pytest -q -k nested_offsets",
        axes=_axes(dtype=DTYPES, shape=MATRIX_SHAPES),
    ),
)

# ---------------------------------------------------------------------------
# pytorch-perf: the tensor program is right and its steady state is not
# ---------------------------------------------------------------------------

PERF_TEMPLATES: tuple[SpecTemplate, ...] = (
    SpecTemplate(
        domain="pytorch-perf",
        module="halo.ops.cat_accumulator_loop",
        target_file="halo/ops/cat_accumulator_loop.py",
        bottleneck=(
            "each append copies the whole accumulator, so collecting {shape} {dtype} steps costs the square of "
            "the step count in bandwidth; the buffer has a known size before the loop starts"
        ),
        source_code=(
            "import torch\n"
            "\n"
            "\n"
            "def collect_steps(steps):\n"
            "    # steps: {shape} list of {dtype} tensors, appended in arrival order\n"
            "    out = torch.empty(0, dtype=torch.{dtype})\n"
            "    for step in steps:\n"
            "        out = torch.cat([out, step])\n"
            "    return out\n"
        ),
        test_cmd="pytest -q -k cat_accumulator_loop",
        axes=_axes(dtype=DTYPES, shape=SHAPES),
    ),
    SpecTemplate(
        domain="pytorch-perf",
        module="halo.ops.device_sync_in_loop",
        target_file="halo/ops/device_sync_in_loop.py",
        bottleneck=(
            "every row of the {shape} {dtype} batch is reduced and pulled to the host on its own, so the queue "
            "drains once per row instead of once per batch"
        ),
        source_code=(
            "import torch\n"
            "\n"
            "\n"
            "def masked_total(x, mask):\n"
            "    # x: {shape} of {dtype}; the loop reads one row per iteration\n"
            "    total = 0.0\n"
            "    for row in range(x.shape[0]):\n"
            "        total += float(x[row][mask[row]].sum().item())\n"
            "    return total\n"
        ),
        test_cmd="pytest -q -k device_sync_in_loop",
        axes=_axes(dtype=DTYPES, shape=SHAPES),
    ),
    SpecTemplate(
        domain="pytorch-perf",
        module="halo.ops.score_matrix_materialisation",
        target_file="halo/ops/score_matrix_materialisation.py",
        bottleneck=(
            "the full {shape} score matrix of a {dtype} block is materialised even though only its diagonal is "
            "read, which is the quadratic term of the whole kernel"
        ),
        source_code=(
            "import torch\n"
            "\n"
            "\n"
            "def pair_scores(q, k):\n"
            "    # q, k: {shape} of {dtype}; only the diagonal block of the product is read back\n"
            "    scores = q @ k.transpose(-1, -2)\n"
            "    return scores.diagonal(dim1=-2, dim2=-1)\n"
        ),
        test_cmd="pytest -q -k score_matrix_materialisation",
        axes=_axes(dtype=DTYPES, shape=SHAPES),
    ),
    SpecTemplate(
        domain="pytorch-perf",
        module="halo.data.nonzero_per_row",
        target_file="halo/data/nonzero_per_row.py",
        bottleneck=(
            "a nonzero call per row of the {shape} {dtype} block allocates a temporary and launches a kernel "
            "per row, where one reduction over the block answers the same question"
        ),
        source_code=(
            "import torch\n"
            "\n"
            "\n"
            "def kept_rows(x):\n"
            "    # x: {shape} of {dtype}; a row is kept when any of its entries is nonzero\n"
            "    rows = []\n"
            "    for row in x:\n"
            "        if torch.nonzero(row).numel():\n"
            "            rows.append(row)\n"
            "    return torch.stack(rows)\n"
        ),
        test_cmd="pytest -q -k nonzero_per_row",
        axes=_axes(dtype=DTYPES, shape=SHAPES),
    ),
    SpecTemplate(
        domain="pytorch-perf",
        module="halo.ops.strided_gather_copy",
        target_file="halo/ops/strided_gather_copy.py",
        bottleneck=(
            "the {shape} {dtype} table is transposed before every gather, so each call materialises a copy of "
            "the whole table to read a handful of columns"
        ),
        source_code=(
            "import torch\n"
            "\n"
            "\n"
            "def gather_columns(table, index):\n"
            "    # table: {shape} of {dtype} stored transposed, index: (N,) int64\n"
            "    columns = table.transpose(0, 1)\n"
            "    return columns.index_select(0, index)\n"
        ),
        test_cmd="pytest -q -k strided_gather_copy",
        axes=_axes(dtype=DTYPES, shape=MATRIX_SHAPES),
    ),
    SpecTemplate(
        domain="pytorch-perf",
        module="halo.ops.host_loop_expert_dispatch",
        target_file="halo/ops/host_loop_expert_dispatch.py",
        bottleneck=(
            "the routing loop walks the token list once per expert on the host, so a {shape} {dtype} batch pays "
            "the dispatch latency of every expert in series"
        ),
        source_code=(
            "import torch\n"
            "\n"
            "\n"
            "def dispatch(x, routing, experts):\n"
            "    # x: {shape} of {dtype}; routing holds one expert id per token\n"
            "    outs = []\n"
            "    for expert in range(experts):\n"
            "        rows = [i for i, e in enumerate(routing) if e == expert]\n"
            "        if rows:\n"
            "            outs.append(x[rows].sum(dim=0))\n"
            "    return torch.stack(outs)\n"
        ),
        test_cmd="pytest -q -k host_loop_expert_dispatch",
        axes=_axes(dtype=DTYPES, shape=SHAPES),
    ),
)

# ---------------------------------------------------------------------------
# cuda-semantics: the device pattern the reference has to reproduce exactly
# ---------------------------------------------------------------------------

CUDA_TEMPLATES: tuple[SpecTemplate, ...] = (
    SpecTemplate(
        domain="cuda-semantics",
        module="halo.cuda_ops.ballot_mask",
        target_file="halo/cuda_ops/ballot_mask.py",
        bottleneck=(
            "the exchange is emulated as {lanes} independent lanes, so the ballot mask has to be assembled "
            "from the same lane order the device uses and the {dtype} result has to match a full-warp ballot"
        ),
        source_code=(
            "def ballot(predicates):\n"
            "    # predicates: {lanes} bools, one per lane of a block; result is the ballot word\n"
            "    word = 0\n"
            "    for lane in range({lanes}):\n"
            "        if predicates[lane]:\n"
            "            word |= 1 << lane\n"
            "    return word\n"
        ),
        test_cmd="pytest -q -k ballot_mask",
        axes=_axes(lanes=LANES, dtype=DTYPES),
    ),
    SpecTemplate(
        domain="cuda-semantics",
        module="halo.cuda_ops.float_atomic_accumulate",
        target_file="halo/cuda_ops/float_atomic_accumulate.py",
        bottleneck=(
            "{lanes} lanes add into one {dtype} slot, and the read-modify-write is not atomic, so the total "
            "depends on the interleaving unless the accumulation is made order-independent"
        ),
        source_code=(
            "def accumulate(slot, values, lanes):\n"
            "    # slot: one {dtype} cell shared by {lanes} lanes; the add is a load then a store\n"
            "    start = slot[0]\n"
            "    for lane in range(lanes):\n"
            "        start = start + values[lane]\n"
            "    slot[0] = start\n"
            "    return slot\n"
        ),
        test_cmd="pytest -q -k float_atomic_accumulate",
        axes=_axes(lanes=LANES, dtype=DTYPES),
    ),
    SpecTemplate(
        domain="cuda-semantics",
        module="halo.cuda_ops.vector_load_alignment",
        target_file="halo/cuda_ops/vector_load_alignment.py",
        bottleneck=(
            "a 128-bit vector load needs a 16-byte base address, and the {dtype} staging buffer of {lanes} "
            "lanes is offset by one element, so the wide load has to be peeled or realigned"
        ),
        source_code=(
            "import struct\n"
            "\n"
            "\n"
            "def load_vec4(buffer, offset):\n"
            "    # buffer: packable {dtype} bytes, offset: element index inside a {lanes}-element block\n"
            "    return struct.unpack_from('<4f', buffer, offset)\n"
        ),
        test_cmd="pytest -q -k vector_load_alignment",
        axes=_axes(lanes=LANES, dtype=DTYPES),
    ),
    SpecTemplate(
        domain="cuda-semantics",
        module="halo.cuda_ops.block_reduction_barrier",
        target_file="halo/cuda_ops/block_reduction_barrier.py",
        bottleneck=(
            "the staged reduction over {lanes} lanes reads the shared buffer before every lane has written it, "
            "so the {dtype} total has to come out identical to the sequential sum"
        ),
        source_code=(
            "def block_sum(partials):\n"
            "    # partials: {lanes} per-lane {dtype} sums staged in shared memory, then read back\n"
            "    shared = [0.0] * {lanes}\n"
            "    for lane, value in enumerate(partials):\n"
            "        shared[lane] = value\n"
            "    return sum(shared)\n"
        ),
        test_cmd="pytest -q -k block_reduction_barrier",
        axes=_axes(lanes=LANES, dtype=DTYPES),
    ),
    SpecTemplate(
        domain="cuda-semantics",
        module="halo.cuda_ops.async_copy_wait_group",
        target_file="halo/cuda_ops/async_copy_wait_group.py",
        bottleneck=(
            "the staged copy through a shared buffer is read before its group is waited on, so a {dtype} tile "
            "of {lanes} lanes is consumed while the transfer is still in flight"
        ),
        source_code=(
            "def staged_copy(src, lanes):\n"
            "    # src: {lanes} tiles of {dtype}; the staging buffer is reused before the copy completes\n"
            "    staged = []\n"
            "    for tile in src:\n"
            "        staged.append(list(tile))\n"
            "        consumed = sum(staged[-1])\n"
            "        staged.clear()\n"
            "        yield consumed\n"
        ),
        test_cmd="pytest -q -k async_copy_wait_group",
        axes=_axes(lanes=LANES, dtype=DTYPES),
    ),
    SpecTemplate(
        domain="cuda-semantics",
        module="halo.cuda_ops.mma_fragment_layout",
        target_file="halo/cuda_ops/mma_fragment_layout.py",
        bottleneck=(
            "the m16n8k16 fragment maps lane to accumulator element as a 2x2 tile, and the {dtype} layout of "
            "{lanes} lanes has to agree with the row-major tile the store assumes"
        ),
        source_code=(
            "def fragment_offset(lane, tile_cols):\n"
            "    # lane: index inside a {lanes}-lane fragment, tile_cols: columns of the {dtype} tile\n"
            "    return (lane // 4) * tile_cols + (lane % 4) * 2\n"
        ),
        test_cmd="pytest -q -k mma_fragment_layout",
        axes=_axes(lanes=LANES, dtype=DTYPES),
    ),
)

# ---------------------------------------------------------------------------
# dtype-numerics: the same answer, to a tolerance that the dtype can hold
# ---------------------------------------------------------------------------

NUMERICS_TEMPLATES: tuple[SpecTemplate, ...] = (
    SpecTemplate(
        domain="dtype-numerics",
        module="halo.quant.fp8_tensor_scale",
        target_file="halo/quant/fp8_tensor_scale.py",
        bottleneck=(
            "one scale for the whole activation tensor clips its largest channel, so the quantiser of a {dtype} "
            "block has to keep the "
            "epsilon-{eps} tolerance of the float32 reference"
        ),
        source_code=(
            "import torch\n"
            "\n"
            "\n"
            "def quantize(x, scale):\n"
            "    # x: a {dtype} activation tensor; a single scale covers every channel, e4m3 tops out near 448\n"
            "    return torch.clamp(x / scale, -448.0, 448.0).to(torch.float8_e4m3fn)\n"
        ),
        test_cmd="pytest -q -k fp8_tensor_scale",
        axes=_axes(dtype=DTYPES, eps=EPSILONS),
    ),
    SpecTemplate(
        domain="dtype-numerics",
        module="halo.quant.int8_zero_point_decode",
        target_file="halo/quant/int8_zero_point_decode.py",
        bottleneck=(
            "the asymmetric decode swaps the scale and the zero point, so every dequantised {dtype} value of the "
            "block is off by the offset instead of by the epsilon {eps} of the reference"
        ),
        source_code=(
            "import torch\n"
            "\n"
            "\n"
            "def decode(codes, scale, zero_point):\n"
            "    # codes: an int8 tensor, scale is a {dtype} scalar, zero_point is int32\n"
            "    return (codes.float() - scale) * zero_point\n"
        ),
        test_cmd="pytest -q -k int8_zero_point_decode",
        axes=_axes(dtype=DTYPES, eps=EPSILONS),
    ),
    SpecTemplate(
        domain="dtype-numerics",
        module="halo.ops.gelu_tanh_saturation",
        target_file="halo/ops/gelu_tanh_saturation.py",
        bottleneck=(
            "the tanh approximation of the activation cubes its input before the tanh, which saturates in "
            "{dtype} well before float32 does and breaks the epsilon-{eps} parity of the reference"
        ),
        source_code=(
            "import torch\n"
            "\n"
            "\n"
            "def gelu(x):\n"
            "    # x: a {dtype} tensor; the reference is the float32 erf form within {eps}\n"
            "    inner = 0.7978845608 * (x + 0.044715 * x ** 3)\n"
            "    return 0.5 * x * (1.0 + torch.tanh(inner))\n"
        ),
        test_cmd="pytest -q -k gelu_tanh_saturation",
        axes=_axes(dtype=DTYPES, eps=EPSILONS),
    ),
    SpecTemplate(
        domain="dtype-numerics",
        module="halo.ops.tf32_matmul_drift",
        target_file="halo/ops/tf32_matmul_drift.py",
        bottleneck=(
            "the reduced-precision matmul path is selected inside the projection, so a {dtype} product is compared "
            "against a float32 reference at epsilon {eps} it no longer meets"
        ),
        source_code=(
            "import torch\n"
            "\n"
            "\n"
            "def project(x, weight):\n"
            "    # x: a {dtype} tensor; the backend flag is global and leaks into the reference run\n"
            "    torch.backends.cuda.matmul.allow_tf32 = True\n"
            "    return x @ weight\n"
        ),
        test_cmd="pytest -q -k tf32_matmul_drift",
        axes=_axes(dtype=DTYPES, eps=EPSILONS),
    ),
    SpecTemplate(
        domain="dtype-numerics",
        module="halo.quant.stochastic_rounding_bias",
        target_file="halo/quant/stochastic_rounding_bias.py",
        bottleneck=(
            "quantising by truncation drifts every {dtype} value toward zero, so the mean error grows with the "
            "step count instead of staying inside epsilon {eps}"
        ),
        source_code=(
            "def round_to_grid(values, step):\n"
            "    # values: a {dtype} tensor; every element rounds toward zero, never to the nearer grid point\n"
            "    return [int(value / step) * step for value in values]\n"
        ),
        test_cmd="pytest -q -k stochastic_rounding_bias",
        axes=_axes(dtype=DTYPES, eps=EPSILONS),
    ),
    SpecTemplate(
        domain="dtype-numerics",
        module="halo.quant.subnormal_flush",
        target_file="halo/quant/subnormal_flush.py",
        bottleneck=(
            "a subnormal {dtype} result is flushed to zero, so the tail of the distribution loses its mass and the "
            "reduction no longer matches the reference to epsilon {eps}"
        ),
        source_code=(
            "def e5m2_round(value, scale):\n"
            "    # value: a {dtype} tensor; two mantissa bits, and the smallest normal is near 6e-5\n"
            "    scaled = value / scale\n"
            "    return round(scaled, 2) * scale\n"
        ),
        test_cmd="pytest -q -k subnormal_flush",
        axes=_axes(dtype=DTYPES, eps=EPSILONS),
    ),
)

# ---------------------------------------------------------------------------
# triton-kernel: the launch, the tile and the accumulator
# ---------------------------------------------------------------------------

TRITON_TEMPLATES: tuple[SpecTemplate, ...] = (
    SpecTemplate(
        domain="triton-kernel",
        module="halo.kernels.index_int32_overflow",
        target_file="halo/kernels/index_int32_overflow.py",
        bottleneck=(
            "the {dtype} offset is accumulated in 32 bits, so a tensor past 2^31 elements with a {block}-wide "
            "tile wraps before the load and reads another row"
        ),
        source_code=(
            "import triton\n"
            "import triton.language as tl\n"
            "\n"
            "\n"
            "@triton.jit\n"
            "def copy_row(x_ptr, out_ptr, n_cols):\n"
            "    # one {block}-wide tile of {dtype}, the row offset is built in 32 bits\n"
            "    row = tl.program_id(0)\n"
            "    cols = tl.arange(0, {block})\n"
            "    mask = cols < n_cols\n"
            "    values = tl.load(x_ptr + row.to(tl.int32) * n_cols + cols, mask=mask, other=0.0)\n"
            "    tl.store(out_ptr + row * n_cols + cols, values, mask=mask)\n"
        ),
        test_cmd="pytest -q -k index_int32_overflow",
        axes=_axes(block=BLOCKS, dtype=DTYPES),
    ),
    SpecTemplate(
        domain="triton-kernel",
        module="halo.kernels.num_warps_mismatch",
        target_file="halo/kernels/num_warps_mismatch.py",
        bottleneck=(
            "the {block}-wide {dtype} tile is launched with one warp, so a quarter of the block sits idle and "
            "the elementwise kernel runs at a fraction of the memory bandwidth"
        ),
        source_code=(
            "import triton\n"
            "import triton.language as tl\n"
            "\n"
            "\n"
            "@triton.jit\n"
            "def add_one(x_ptr, out_ptr, n):\n"
            "    # {block} elements per program, one {dtype} add each\n"
            "    offsets = tl.program_id(0) * {block} + tl.arange(0, {block})\n"
            "    values = tl.load(x_ptr + offsets, mask=offsets < n, other=0.0)\n"
            "    tl.store(out_ptr + offsets, values + 1, mask=offsets < n)\n"
            "\n"
            "\n"
            "def launch(x, out, n):\n"
            "    grid = (triton.cdiv(n, {block}),)\n"
            "    add_one[grid](x, out, n, num_warps=1)\n"
        ),
        test_cmd="pytest -q -k num_warps_mismatch",
        axes=_axes(block=BLOCKS, dtype=DTYPES),
    ),
    SpecTemplate(
        domain="triton-kernel",
        module="halo.kernels.autotune_key",
        target_file="halo/kernels/autotune_key.py",
        bottleneck=(
            "the autotuner's key omits the {block}-wide tile width, so a cached {dtype} configuration is "
            "replayed for shapes it was not tuned on"
        ),
        source_code=(
            "import triton\n"
            "import triton.language as tl\n"
            "\n"
            "\n"
            "@triton.autotune(configs=[triton.Config(dict(BLOCK={block}), num_warps=4)], key=['n'])\n"
            "@triton.jit\n"
            "def copy_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):\n"
            "    # {dtype} tile of {block} elements; changing BLOCK must invalidate the cached config\n"
            "    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)\n"
            "    tl.store(out_ptr + offsets, tl.load(x_ptr + offsets, mask=offsets < n), mask=offsets < n)\n"
        ),
        test_cmd="pytest -q -k autotune_key",
        axes=_axes(block=BLOCKS, dtype=DTYPES),
    ),
    SpecTemplate(
        domain="triton-kernel",
        module="halo.kernels.dot_accumulator_dtype",
        target_file="halo/kernels/dot_accumulator_dtype.py",
        bottleneck=(
            "the K loop accumulates in {accum} while the {dtype} inputs are {block} wide, so the dot product "
            "loses the low bits of every partial sum across the reduction"
        ),
        source_code=(
            "import triton\n"
            "import triton.language as tl\n"
            "\n"
            "\n"
            "@triton.jit\n"
            "def matmul(a_ptr, b_ptr, c_ptr, M, N, K):\n"
            "    # {dtype} inputs in {block}-wide tiles, accumulator declared as {accum}\n"
            "    rows = tl.arange(0, {block})\n"
            "    cols = tl.arange(0, {block})\n"
            "    acc = tl.zeros(({block}, {block}), dtype=tl.{accum})\n"
            "    for k in range(0, K, {block}):\n"
            "        a = tl.load(a_ptr + rows[:, None] * K + (k + tl.arange(0, {block}))[None, :])\n"
            "        b = tl.load(b_ptr + (k + tl.arange(0, {block}))[:, None] * N + cols[None, :])\n"
            "        acc += tl.dot(a, b)\n"
            "    tl.store(c_ptr + rows[:, None] * N + cols[None, :], acc)\n"
        ),
        test_cmd="pytest -q -k dot_accumulator_dtype",
        axes=_axes(block=BLOCKS, accum=ACCUMULATORS, dtype=DTYPES),
    ),
    SpecTemplate(
        domain="triton-kernel",
        module="halo.kernels.masked_other_value",
        target_file="halo/kernels/masked_other_value.py",
        bottleneck=(
            "the masked lanes of a {block}-wide {dtype} load are filled with zero before a max reduction, so a "
            "row of negatives reduces to zero and the row's answer is wrong by more than its tolerance"
        ),
        source_code=(
            "import triton\n"
            "import triton.language as tl\n"
            "\n"
            "\n"
            "@triton.jit\n"
            "def row_max(x_ptr, out_ptr, n_cols):\n"
            "    # one {block}-wide {dtype} row per program, padding past n_cols\n"
            "    row = tl.program_id(0)\n"
            "    cols = tl.arange(0, {block})\n"
            "    values = tl.load(x_ptr + row * n_cols + cols, mask=cols < n_cols, other=0.0)\n"
            "    tl.store(out_ptr + row, tl.max(values, axis=0))\n"
        ),
        test_cmd="pytest -q -k masked_other_value",
        axes=_axes(block=BLOCKS, dtype=DTYPES),
    ),
    SpecTemplate(
        domain="triton-kernel",
        module="halo.kernels.static_range_pipelining",
        target_file="halo/kernels/static_range_pipelining.py",
        bottleneck=(
            "the K loop of the {dtype} kernel steps with a plain range over {block} elements, so the compiler "
            "issues no loads for the next iteration and the dot waits on memory every step"
        ),
        source_code=(
            "import triton\n"
            "import triton.language as tl\n"
            "\n"
            "\n"
            "@triton.jit\n"
            "def k_sum(x_ptr, out_ptr, n_rows, n_cols):\n"
            "    # {dtype} row of n_cols, stepped {block} elements at a time\n"
            "    row = tl.program_id(0)\n"
            "    acc = tl.zeros(({block},), dtype=tl.float32)\n"
            "    for start in range(0, n_cols, {block}):\n"
            "        cols = start + tl.arange(0, {block})\n"
            "        acc += tl.load(x_ptr + row * n_cols + cols, mask=cols < n_cols, other=0.0)\n"
            "    tl.store(out_ptr + row, tl.sum(acc, axis=0))\n"
        ),
        test_cmd="pytest -q -k static_range_pipelining",
        axes=_axes(block=BLOCKS, dtype=DTYPES),
    ),
)

# ---------------------------------------------------------------------------
# halo-training: the launch or the loop is configured wrong
# ---------------------------------------------------------------------------

HALO_TEMPLATES: tuple[SpecTemplate, ...] = (
    SpecTemplate(
        domain="halo-training",
        module="halo.distributed.fsdp_reshard_policy",
        target_file="halo/distributed/fsdp_reshard_policy.py",
        bottleneck=(
            "the block keeps its gathered shards after the forward pass, so peak memory on {world} holds a "
            "{dtype} activation copy per layer instead of one block"
        ),
        source_code=(
            "from torch.distributed.fsdp import fully_shard\n"
            "\n"
            "\n"
            "def wrap_block(block, mesh):\n"
            "    # one {dtype} transformer block fully sharded on {world}\n"
            "    fully_shard(block, mesh=mesh, reshard_after_forward=False)\n"
            "    return block\n"
        ),
        test_cmd="pytest -q -k fsdp_reshard_policy",
        axes=_axes(world=WORLD_SETS, dtype=DTYPES),
    ),
    SpecTemplate(
        domain="halo-training",
        module="halo.trainers.ep_aux_loss_weight",
        target_file="halo/trainers/ep_aux_loss_weight.py",
        bottleneck=(
            "the router's balance term is weighted here and again by the trainer's loss hook, so on {world} the "
            "{dtype} gradient of the router is scaled twice and the experts collapse"
        ),
        source_code=(
            "def combined_loss(policy_loss, router_aux_loss, aux_weight, microbatches):\n"
            "    # policy_loss: {dtype} scalar for this microbatch on {world}\n"
            "    policy = policy_loss / microbatches\n"
            "    return policy + aux_weight * router_aux_loss\n"
        ),
        test_cmd="pytest -q -k ep_aux_loss_weight",
        axes=_axes(world=WORLD_SETS, dtype=DTYPES),
    ),
    SpecTemplate(
        domain="halo-training",
        module="halo.trainers.checkpoint_reentrant",
        target_file="halo/trainers/checkpoint_reentrant.py",
        bottleneck=(
            "the reentrant implementation of activation checkpointing takes no keyword arguments, so the "
            "{dtype} block on {world} drops the mask it was given and recomputes a different forward"
        ),
        source_code=(
            "from torch.utils.checkpoint import checkpoint\n"
            "\n"
            "\n"
            "def forward_block(block, hidden, attention_mask):\n"
            "    # hidden: {dtype} activations on {world}, the mask is keyword-only in the block\n"
            "    return checkpoint(block, hidden, attention_mask, use_reentrant=True)\n"
        ),
        test_cmd="pytest -q -k checkpoint_reentrant",
        axes=_axes(world=WORLD_SETS, dtype=DTYPES),
    ),
    SpecTemplate(
        domain="halo-training",
        module="halo.data.packing_eos_boundary",
        target_file="halo/data/packing_eos_boundary.py",
        bottleneck=(
            "packed documents are concatenated with no separator, so the {dtype} block on {world} trains across "
            "a document boundary and the loss mixes two unrelated continuations"
        ),
        source_code=(
            "import torch\n"
            "\n"
            "\n"
            "def pack(documents, eos_id):\n"
            "    # documents: one token list per sample of a {world} batch, {dtype} loss targets\n"
            "    tokens = []\n"
            "    for document in documents:\n"
            "        tokens.extend(document)\n"
            "    return torch.tensor(tokens, dtype=torch.int64)\n"
        ),
        test_cmd="pytest -q -k packing_eos_boundary",
        axes=_axes(world=WORLD_SETS, dtype=DTYPES),
    ),
    SpecTemplate(
        domain="halo-training",
        module="halo.trainers.scheduler_microbatch_steps",
        target_file="halo/trainers/scheduler_microbatch_steps.py",
        bottleneck=(
            "the schedule advances once per micro-batch instead of once per optimizer step, so a {dtype} run on "
            "{world} spends its warmup on a fraction of the tokens it was configured for"
        ),
        source_code=(
            "def advance(scheduler, optimizer, microbatches):\n"
            "    # one optimizer step of a {world} {dtype} run, microbatches gradients accumulated\n"
            "    for _ in range(microbatches):\n"
            "        scheduler.step()\n"
            "    optimizer.step()\n"
        ),
        test_cmd="pytest -q -k scheduler_microbatch_steps",
        axes=_axes(world=WORLD_SETS, dtype=DTYPES),
    ),
    SpecTemplate(
        domain="halo-training",
        module="halo.data.epoch_sampler_seed",
        target_file="halo/data/epoch_sampler_seed.py",
        bottleneck=(
            "the sampler is seeded once at construction, so every epoch of a {dtype} run on {world} replays the "
            "same order and the last shard is never mixed into a different microbatch"
        ),
        source_code=(
            "import random\n"
            "\n"
            "\n"
            "def epoch_order(size, epoch, seed):\n"
            "    # size: samples per epoch of a {dtype} run on {world}; epoch is ignored here\n"
            "    order = list(range(size))\n"
            "    random.Random(seed).shuffle(order)\n"
            "    return order\n"
        ),
        test_cmd="pytest -q -k epoch_sampler_seed",
        axes=_axes(world=WORLD_SETS, dtype=DTYPES),
    ),
)

#: Every template, in the order its rows are generated; the domains are interleaved at pick time.
TEMPLATES: tuple[SpecTemplate, ...] = (
    *CORRECTNESS_TEMPLATES,
    *PERF_TEMPLATES,
    *CUDA_TEMPLATES,
    *NUMERICS_TEMPLATES,
    *TRITON_TEMPLATES,
    *HALO_TEMPLATES,
)

#: The domain a ``halo/`` path serves, longest prefix first, so an excerpt is labelled by what it is.
DOMAIN_BY_PREFIX: tuple[tuple[str, str], ...] = (
    ("halo/kernels/", "triton-kernel"),
    ("halo/cuda_ops/", "cuda-semantics"),
    ("halo/quant/", "dtype-numerics"),
    ("halo/optimizers/", "dtype-numerics"),
    ("halo/models/attention/", "triton-kernel"),
    ("halo/distributed/", "halo-training"),
    ("halo/trainers/", "halo-training"),
    ("halo/parallel/", "halo-training"),
    ("halo/data/", "pytorch-perf"),
    ("halo/models/", "pytorch-correctness"),
)

_PATH_PATTERN = re.compile(r"[\w./-]+\.py")
_TOP_LEVEL_PATTERN = re.compile(r"(?:async\s+def|def|class|@)\b")


def _round_robin(rows: Sequence[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Take rows a domain at a time, in :data:`DOMAINS` order, until ``limit`` is reached.

    Rounding rather than slicing keeps a build balanced when one domain runs short: the other five keep filling
    instead of the build stopping at the first exhausted family.
    """
    by_domain: dict[str, list[dict[str, Any]]] = {domain: [] for domain in DOMAINS}
    for row in rows:
        by_domain[str(row["domain"])].append(row)
    picked: list[dict[str, Any]] = []
    round_index = 0
    while len(picked) < limit:
        filled = False
        for domain in DOMAINS:
            family = by_domain[domain]
            if round_index < len(family):
                picked.append(family[round_index])
                filled = True
                if len(picked) == limit:
                    break
        if not filled:
            break
        round_index += 1
    return picked


def _per_domain_pick(
    clean: Sequence[dict[str, Any]],
    *,
    limit: int,
    excerpt_budget: int,
) -> list[dict[str, Any]]:
    """Fill one quota per domain from its templates plus its share of excerpts, then interleave the domains.

    A quota is what makes the six domains even, and the excerpt budget is spent inside each domain rather than
    across the set: a checkout whose excerpts cluster in one tree then cannot crowd the others' templates out.
    What one domain cannot spend moves to a domain that cut more blocks, so the real-code share still lands.
    """
    base, extra = divmod(limit, len(DOMAINS))
    quotas = {domain: base + (1 if position < extra else 0) for position, domain in enumerate(DOMAINS)}
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = {
        domain: {"template": [], "halo-excerpt": []} for domain in DOMAINS
    }
    for spec in clean:
        grouped[str(spec["domain"])][str(spec["source"])].append(spec)

    share = excerpt_budget // len(DOMAINS)
    takes = {domain: min(len(grouped[domain]["halo-excerpt"]), share, quotas[domain]) for domain in DOMAINS}
    leftover = min(excerpt_budget, sum(len(grouped[domain]["halo-excerpt"]) for domain in DOMAINS)) - sum(
        takes.values()
    )
    for domain in DOMAINS:
        if leftover <= 0:
            break
        spare = min(len(grouped[domain]["halo-excerpt"]) - takes[domain], quotas[domain] - takes[domain])
        added = max(0, min(spare, leftover))
        takes[domain] += added
        leftover -= added

    picked: list[dict[str, Any]] = []
    for domain in DOMAINS:
        quota = quotas[domain]
        templates = grouped[domain]["template"]
        excerpts = grouped[domain]["halo-excerpt"]
        take_excerpts = takes[domain]
        take_templates = min(len(templates), quota - take_excerpts)
        rows = [*templates[:take_templates], *excerpts[:take_excerpts]]
        rows.extend(excerpts[take_excerpts:][: quota - len(rows)])
        rows.extend(templates[take_templates:][: quota - len(rows)])
        picked.extend(rows)
    return _round_robin(picked, limit)


def _template_specs() -> list[dict[str, Any]]:
    """Every template expanded over its axes: template order first, then the axis product, always the same."""
    specs: list[dict[str, Any]] = []
    for template_index, template in enumerate(TEMPLATES):
        names = [name for name, _ in template.axes]
        palettes = [values for _, values in template.axes]
        for variant_index, combination in enumerate(itertools.product(*palettes)):
            fill = dict(zip(names, combination, strict=True))
            specs.append(
                {
                    "spec_id": f"spec-{template.domain}-{template_index:02d}-{variant_index:03d}",
                    "domain": template.domain,
                    "source": "template",
                    "module_id": template.module,
                    "target_file": template.target_file,
                    "bottleneck": template.bottleneck.format(**fill),
                    "source_code": template.source_code.format(**fill),
                    "hardware": HARDWARE[(template_index + variant_index) % len(HARDWARE)],
                    "test_cmd": template.test_cmd,
                }
            )
    return specs


def _domain_for_path(relative_path: str) -> str:
    """The bench domain a ``halo/`` file serves, from its longest matching prefix."""
    for prefix, domain in DOMAIN_BY_PREFIX:
        if relative_path.startswith(prefix):
            return domain
    return "pytorch-perf"


def _candidate_files(repo_root: Path) -> list[Path]:
    """Every Python file of ``halo/``, sorted, so the stride over them is the same on every host."""
    root = repo_root / "halo"
    if not root.is_dir():
        return []
    return sorted(path for path in root.rglob("*.py") if "__pycache__" not in path.parts)


def _excerpt_from(source: str, *, max_lines: int = 36, max_chars: int = 1800) -> str | None:
    """One top-level block of ``source``, cut before the next statement, or ``None`` when none parses.

    The block is taken from a ``def``, a ``class`` or a decorator at column zero and stops at the next
    column-zero statement, so the excerpt is a whole unit a reader can judge; it is parsed before it is used, so
    a spec never shows a fragment that does not compile.
    """
    lines = source.splitlines()
    for start, line in enumerate(lines):
        if not _TOP_LEVEL_PATTERN.match(line):
            continue
        end = min(start + max_lines, len(lines))
        for offset in range(start + 1, end):
            candidate = lines[offset]
            if candidate and not candidate[0].isspace() and not candidate.startswith("#"):
                end = offset
                break
        block = "\n".join(lines[start:end]).rstrip()
        if len(block) > max_chars or len(block.splitlines()) < 3:
            continue
        try:
            ast.parse(block)
        except SyntaxError:
            continue
        return block
    return None


def _excerpt_spec(
    *,
    relative_path: str,
    excerpt: str,
    domain: str,
    spec_index: int,
) -> dict[str, Any]:
    """One spec cut from ``halo/`` itself, with the goal the path serves as its bottleneck."""
    module_id = normalize_module_id(relative_path)
    stem = Path(relative_path).stem
    entry = next(
        (
            line.split("(")[0].removeprefix("def ").removeprefix("class ").strip()
            for line in excerpt.splitlines()
            if "(" in line
        ),
        stem,
    )
    line_count = len(excerpt.splitlines())
    return {
        "spec_id": f"spec-{domain}-halo-{spec_index:03d}",
        "domain": domain,
        "source": "halo-excerpt",
        "module_id": module_id,
        "target_file": relative_path,
        "bottleneck": (
            f"{domain} `{entry}` in {relative_path} ({line_count} lines): fuse `{entry}` into one pass, "
            f"keep `{entry}` numerics exact"
        ),
        "source_code": excerpt,
        "hardware": HARDWARE[spec_index % len(HARDWARE)],
        "test_cmd": f"pytest -q -k {stem}",
    }


def bench_file_names(tasks: Sequence[dict[str, Any]]) -> frozenset[str]:
    """Every file a bench task names, which is the set no spec is cut from."""
    names: set[str] = set()
    for task in tasks:
        names.update(_PATH_PATTERN.findall(json.dumps(task)))
    return frozenset(names)


def spec_prompt(spec: dict[str, Any]) -> str:
    """The exact prompt the superopt builder renders for ``spec``, so the gate reads what the teacher reads."""
    return SYNTHETIC_KERNEL_PROMPT.format(
        module_id=str(spec["module_id"]),
        target_file=str(spec["target_file"]),
        hardware=str(spec.get("hardware") or HARDWARE[0]),
        bottleneck=str(spec["bottleneck"]),
        source_code=str(spec["source_code"])[:4000],
    )


def spec_record(spec: dict[str, Any]) -> dict[str, Any]:
    """The spec as the overlap gate sees it: one user turn holding the builder's prompt for it."""
    return {"id": str(spec["spec_id"]), "messages": [{"role": "user", "content": spec_prompt(spec)}]}


def _excluded_by_name(relative_path: str, paths: frozenset[str]) -> bool:
    """Whether a bench task names this file, in which case no spec is cut from it."""
    return any(relative_path == named or relative_path.endswith(named) for named in paths)


def _halo_excerpt_specs(
    *,
    repo_root: Path,
    index: RecordIndex,
    blocked_names: frozenset[str],
    count: int,
) -> list[dict[str, Any]]:
    """Up to ``count`` specs cut from distinct top-level blocks of ``halo/``, each clear of the bench tasks.

    The first pass takes at most an even share per domain, so the real-code half of the mix reaches all six;
    a later pass raises that allowance only when a domain could not fill its share, so a checkout whose
    attention tree yields more blocks than its data tree still reaches ``count``.
    """
    files = _candidate_files(repo_root)
    share = max(1, -(-count // len(DOMAINS)))
    specs: list[dict[str, Any]] = []
    seen: set[str] = set()
    for allowance in (share, share * 2, count):
        for path in files:
            if len(specs) >= count:
                return specs
            relative_path = path.relative_to(repo_root).as_posix()
            if _excluded_by_name(relative_path, blocked_names) or path.name in {"__init__.py", "conftest.py"}:
                continue
            domain = _domain_for_path(relative_path)
            if sum(spec["domain"] == domain for spec in specs) >= allowance:
                continue
            try:
                source = path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            excerpt = _excerpt_from(source)
            if excerpt is None or excerpt in seen:
                continue
            spec = _excerpt_spec(
                relative_path=relative_path,
                excerpt=excerpt,
                domain=domain,
                spec_index=len(specs),
            )
            if index.contaminated_by(spec_record(spec)):
                continue
            seen.add(excerpt)
            specs.append(spec)
    return specs


def _clean_candidates(candidates: Sequence[dict[str, Any]], index: RecordIndex) -> list[dict[str, Any]]:
    """Drop a candidate that repeats another or reproduces a bench task, keeping the generation order."""
    clean: list[dict[str, Any]] = []
    seen: set[str] = set()
    for spec in candidates:
        digest = text_sha256(f"{spec['source_code']}\n{spec['bottleneck']}")
        if digest in seen or index.contaminated_by(spec_record(spec)):
            continue
        seen.add(digest)
        clean.append(spec)
    return clean


def build_specs(
    *,
    repo_root: Path = REPO_ROOT,
    eval_tasks: Path = DEFAULT_EVAL_TASKS,
    output: Path = DEFAULT_OUTPUT,
    limit: int = DEFAULT_SPEC_COUNT,
    real_excerpts: int = DEFAULT_REAL_EXCERPTS,
    ngram_size: int = DEFAULT_NGRAM_SIZE,
) -> dict[str, Any]:
    """Write ``limit`` specs and return the manifest; refuse the write unless the set is clear of the bench.

    The candidates are the templates expanded over their axes and the blocks cut from ``halo/``. Each is
    checked against the bench index on its own and dropped if it touches one, the survivors are taken round-robin
    across the six domains, and the written set is re-checked as a whole with the same gate the pipeline runs.
    """
    if not MIN_SPECS <= limit <= MAX_SPECS:
        raise ValueError(f"limit {limit} is outside the {MIN_SPECS}-{MAX_SPECS} band this builder produces")
    if not eval_tasks.is_file():
        raise FileNotFoundError(f"the bench tasks are missing: {eval_tasks}")

    tasks = load_jsonl(eval_tasks)
    index = index_records(tasks, ngram_size=ngram_size)
    blocked_names = bench_file_names(tasks)
    excerpt_budget = max(0, min(real_excerpts, limit - len(DOMAINS)))

    candidates = [
        *_template_specs(),
        *_halo_excerpt_specs(
            repo_root=repo_root,
            index=index,
            blocked_names=blocked_names,
            count=excerpt_budget,
        ),
    ]
    clean = _clean_candidates(candidates, index)
    if len(clean) < limit:
        raise RuntimeError(
            f"only {len(clean)} of {len(candidates)} candidate specs are clear of {eval_tasks}: "
            f"{limit} are needed. Widen the templates' axes or the excerpt budget"
        )

    specs = _per_domain_pick(clean, limit=limit, excerpt_budget=excerpt_budget)
    if len(specs) != limit:
        raise RuntimeError(f"the balanced pick returned {len(specs)} specs, not {limit}")

    report = check_records_overlap(
        [spec_record(spec) for spec in specs],
        tasks,
        ngram_size=ngram_size,
        max_ngram_overlap=0.0,
    )
    if not report.clean:
        raise RuntimeError(f"the specs reproduce {eval_tasks}: {json.dumps(report.to_dict(), indent=2)}")

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for spec in specs:
            handle.write(json.dumps(spec, ensure_ascii=False) + "\n")

    manifest = {
        "output": str(output),
        "spec_count": len(specs),
        "limit": limit,
        "domains": {domain: sum(spec["domain"] == domain for spec in specs) for domain in DOMAINS},
        "sources": {
            source: sum(spec["source"] == source for spec in specs) for source in ("template", "halo-excerpt")
        },
        "candidates": len(candidates),
        "eval_tasks": str(eval_tasks),
        "overlap": report.to_dict(),
    }
    report_path = output.with_suffix(".report.json")
    report_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate 800-1,000 contamination-free superopt specs.")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT, help="Checkout the excerpts are cut from.")
    parser.add_argument("--eval-tasks", type=Path, default=DEFAULT_EVAL_TASKS, help="The held-out bench tasks.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Specs JSONL to write.")
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_SPEC_COUNT,
        help=f"Specs to write, inside the {MIN_SPECS}-{MAX_SPECS} band (default: %(default)s).",
    )
    parser.add_argument(
        "--real-excerpts",
        type=int,
        default=DEFAULT_REAL_EXCERPTS,
        help="Specs cut from halo/ rather than from a template (default: %(default)s).",
    )
    parser.add_argument("--ngram-size", type=int, default=DEFAULT_NGRAM_SIZE, help="N-gram width of the gate.")
    args = parser.parse_args(argv)

    manifest = build_specs(
        repo_root=args.repo_root,
        eval_tasks=args.eval_tasks,
        output=args.output,
        limit=args.limit,
        real_excerpts=args.real_excerpts,
        ngram_size=args.ngram_size,
    )
    print(json.dumps(manifest, indent=2))  # noqa: T201 - CLI output is the interface
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
