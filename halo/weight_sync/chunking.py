"""How the streamed weight sync cuts its chunks. Snapshots stay off pinned host memory, as a chunk that transits the
host is copied out and back over PCIe, and those two copies would set the rate instead of the fabric."""

from collections.abc import Callable, Iterable, Sequence

import torch
from torch.distributed.tensor import DTensor

from halo.kernels.lowp.block_fp8 import SCALE_SUFFIX
from halo.weight_sync.transport.packed_broadcast import PACKED_BUFFER_BYTES

# The chunk budget is the packed geometry, read once at import: a chunk is packed into buffers of that size, and the
# engine is told the same size at /init_weight_transfer_engine, so a chunk above it would carry a buffer the engine
# never declared. One knob moves both (``HALO_WEIGHT_SYNC_CHUNK_MB``).
WEIGHT_SYNC_CHUNK_BYTES = PACKED_BUFFER_BYTES


#: The chunking policies :func:`plan_chunks` knows. ``greedy`` is what the streaming push does today; the other two
#: exist to measure what reordering would buy, since the wire order is the plan's identity.
CHUNK_POLICIES: tuple[str, ...] = ("greedy", "contiguous-optimal", "sorted-desc")


def plan_chunks(members: Sequence[tuple[str, int]], *, budget: int, policy: str = "greedy") -> list[list[int]]:
    """The chunk partition of ``members`` — ``(name, nbytes)`` in wire order — under ``policy``, as index lists.

    ``greedy`` is the streaming push's own rule: take members in order until the next one would pass ``budget``, so
    the partition is contiguous and in wire order. ``contiguous-optimal`` finds the fewest contiguous chunks by
    dynamic programming, which is the ceiling for any policy that may not reorder. ``sorted-desc`` takes the largest
    member first and then fills greedily, which *does* reorder; the packed-wire signature is ``(dtype, shape, nbytes)``
    per member in wire order, so a plan it produces is not one the streamed push can send.

    A member larger than ``budget`` opens a chunk of its own under every policy, as :func:`chunk_is_full` allows:
    the alternative is a plan that cannot represent a model at all.
    """
    if policy not in CHUNK_POLICIES:
        raise ValueError(f"unknown chunk policy {policy!r}; expected one of {list(CHUNK_POLICIES)}")
    sizes = [nbytes for _, nbytes in members]
    if not sizes:
        return []
    if policy == "greedy":
        order = list(range(len(sizes)))
        return _fill_in_order(order, sizes, budget)
    if policy == "sorted-desc":
        order = sorted(range(len(sizes)), key=lambda index: (-sizes[index], index))
        return _fill_in_order(order, sizes, budget)
    return _contiguous_optimal(sizes, budget)


def _fill_in_order(order: Sequence[int], sizes: Sequence[int], budget: int) -> list[list[int]]:
    """``order`` cut where the next member would pass ``budget``, one chunk per oversized member on its own."""
    chunks: list[list[int]] = []
    current: list[int] = []
    buffered = 0
    for index in order:
        size = sizes[index]
        if current and buffered + size > budget:
            chunks.append(current)
            current, buffered = [], 0
        current.append(index)
        buffered += size
    if current:
        chunks.append(current)
    return chunks


def _contiguous_optimal(sizes: Sequence[int], budget: int) -> list[list[int]]:
    """Fewest contiguous chunks by dynamic programming: ``best[i]`` is the cheapest partition of ``sizes[:i]``."""
    count = len(sizes)
    best = [0] + [count + 1] * count
    cut = [0] * (count + 1)
    for end in range(1, count + 1):
        buffered = 0
        for start in range(end - 1, -1, -1):
            buffered += sizes[start]
            if buffered > budget and start < end - 1:
                break
            if best[start] + 1 < best[end]:
                best[end] = best[start] + 1
                cut[end] = start
    chunks: list[list[int]] = []
    end = count
    while end > 0:
        start = cut[end]
        chunks.append(list(range(start, end)))
        end = start
    return chunks[::-1]


def chunk_fill_ratios(members: Sequence[tuple[str, int]], chunks: Sequence[Sequence[int]], budget: int) -> list[float]:
    """Each chunk's bytes as a fraction of ``budget``; the tail a greedy partition leaves is what it wastes."""
    return [sum(members[index][1] for index in chunk) / budget for chunk in chunks]


def chunk_is_full(buffered_bytes: int, nbytes: int, budget: int) -> bool:
    """Whether a chunk holding ``buffered_bytes`` closes before taking a member of ``nbytes``, so that no multi-member
    chunk carries a buffer past ``budget``. An empty chunk never closes, which lets a member larger than the budget
    open a chunk of its own."""
    return buffered_bytes > 0 and buffered_bytes + nbytes > budget


# A block-FP8 weight and its scale are one co-load group of two, found by dtype and name, as the engine re-derives a
# layer's kernel tensors only once both have landed.
_FP8_PAIR_GROUP = -1
_FP8_PAIR_SIZE = 2


def describe_chunk(chunk: list[tuple[str, torch.Tensor]]) -> tuple[list[str], list[str], list[list[int]]]:
    """``(names, dtype names, shapes)`` of one chunk in wire order, as both engines' update requests declare it."""
    names = [name for name, _ in chunk]
    dtypes = [str(param.dtype).split(".")[-1] for _, param in chunk]
    shapes = [list(param.shape) for _, param in chunk]
    return names, dtypes, shapes


def _co_load_key(name: str, tensor: torch.Tensor, groups: tuple[tuple[str, ...], ...]) -> tuple[int, str] | None:
    """``(group index, module prefix)`` of a parameter one of ``groups`` claims, else ``None``; a block-FP8 weight and
    its ``_scale_inv`` share the group :data:`_FP8_PAIR_GROUP` keyed by the weight's name."""
    if tensor.dtype == torch.float8_e4m3fn:
        return _FP8_PAIR_GROUP, name
    if name.endswith(".weight" + SCALE_SUFFIX):
        return _FP8_PAIR_GROUP, name.removesuffix(SCALE_SUFFIX)
    for index, suffixes in enumerate(groups):
        for suffix in suffixes:
            if name == suffix or name.endswith("." + suffix):
                return index, name[: len(name) - len(suffix)]
    return None


def split_co_loaded(
    chunk: list[tuple[str, torch.Tensor]], groups: tuple[tuple[str, ...], ...]
) -> tuple[list[tuple[str, torch.Tensor]], list[tuple[str, torch.Tensor]]]:
    """``(sendable, held)``, order kept: a co-load group not yet complete in ``chunk`` waits for its partners."""
    keys = [_co_load_key(name, tensor, groups) for name, tensor in chunk]
    members: dict[tuple[int, str], set[str]] = {}
    for (name, _), key in zip(chunk, keys, strict=True):
        if key is not None:
            members.setdefault(key, set()).add(name)
    sendable, held = [], []
    for item, key in zip(chunk, keys, strict=True):
        size = None if key is None else _FP8_PAIR_SIZE if key[0] == _FP8_PAIR_GROUP else len(groups[key[0]])
        complete = key is None or len(members[key]) == size
        (sendable if complete else held).append(item)
    return sendable, held


def declared_co_load_groups(
    groups: tuple[tuple[str, ...], ...], module_names: Iterable[str]
) -> tuple[tuple[str, ...], ...]:
    """Narrowed to what ``module_names`` carries; an MLA block without ``q_lora_rank`` has no ``q_a_proj``."""
    names = set(module_names)

    def declared(suffix: str) -> bool:
        module = suffix.rsplit(".", 1)[0]
        return any(name == module or name.endswith("." + module) for name in names)

    return tuple(tuple(suffix for suffix in group if declared(suffix)) for group in groups)


def resolve_sync_device(device: torch.device | str | int) -> torch.device:
    """The explicit ``cuda:N`` form of ``device``, as ``torch.device("cuda")`` compares unequal to ``cuda:0``."""
    if isinstance(device, torch.device):
        resolved = device
    elif isinstance(device, int):
        resolved = torch.device("cuda", device)
    else:
        resolved = torch.device(device)
    if resolved.type == "cuda" and resolved.index is None:
        resolved = torch.device("cuda", torch.cuda.current_device())
    return resolved


def snapshot_to_sync_device(
    name: str,
    weights: torch.Tensor,
    *,
    device: torch.device | None,
    buffered_bytes: int,
    budget: int,
    flush: Callable[[], None],
    owned: bool = False,
) -> torch.Tensor:
    """A contiguous copy of ``weights`` on ``device`` (the source's when ``None``), after ``flush`` sent the pending
    chunk if ``weights`` would pass ``budget``. An alias would let the next optimizer step rewrite a buffered weight.
    ``owned`` says the caller made ``weights`` for this push and keeps no other reference, so a contiguous one already
    on ``device`` is its own snapshot. Async, completed by the flush. A param no broadcast can carry raises first, before it can quiesce an engine."""
    if isinstance(weights, DTensor):
        raise TypeError(
            f"Parameter {name!r} is a DTensor: the weight-sync client broadcasts raw local storage but "
            f"describes it with the global shape, so a sharded param would be read past its shard. "
            f"Materialize it first (materialize_dtensor / full_tensor)."
        )
    if weights.ndim == 0:
        raise ValueError(
            f"Parameter {name!r} is 0-dimensional: the broadcast protocols re-view every tensor as bytes, "
            f"which needs a last dimension, and the consumer rebuilds it from the declared shape. "
            f"Give the parameter an explicit shape (e.g. (1,)) in the model."
        )
    if chunk_is_full(buffered_bytes, weights.nbytes, budget):
        flush()
    if owned and weights.is_contiguous() and (device is None or weights.device == device):
        return weights
    snapshot = torch.empty_like(weights, memory_format=torch.contiguous_format, device=device)
    snapshot.copy_(weights.detach(), non_blocking=True)
    return snapshot
