"""What the packed wire owes the chunk it was declared from: every byte of every declared tensor, in declared order, once.

The engine rebuilds each weight from the buffer the client declares, so a layout that reorders, drops or overlaps one
tensor serves weights nobody trained, while the declaration itself still reads back correctly. These are the
invariants that make that impossible on the client's own bytes.
"""

import pytest
import torch

import halo.weight_sync.staging as staging_module
from halo.weight_sync.chunking import describe_chunk
from halo.weight_sync.staging import ArenaChunkStager
from halo.weight_sync.transport.packed_broadcast import pack_tensors, pack_tensors_into_arena


def _chunk() -> list[tuple[str, torch.Tensor]]:
    """Mixed dtypes and shapes, one non-contiguous, so a byte layout can only be right by construction. The last two
    members share a dtype, so a buffer of several of them lands after a buffer that took arena space."""
    return [
        ("a.weight", torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)),
        ("b.weight", torch.linspace(-3.5, 3.5, 9, dtype=torch.float32).reshape(3, 3).t()),
        ("c.scale", torch.arange(5, dtype=torch.float32)),
        ("d.bias", torch.tensor([10, -20, 30, 40], dtype=torch.int32)),
        ("e.weight", torch.arange(16, dtype=torch.uint8)),
        ("f.weight", torch.arange(8, dtype=torch.bfloat16)),
        ("g.weight", torch.arange(8, 16, dtype=torch.bfloat16)),
    ]


def _rebuild_from_declaration(
    chunk: list[tuple[str, torch.Tensor]], wire: list[torch.Tensor]
) -> dict[str, torch.Tensor]:
    """The chunk as the engine reads it: the declared shapes and dtypes, cut in order out of the buffers it received."""
    names, dtype_names, shapes = describe_chunk(chunk)
    flat = torch.cat([buffer.reshape(-1) for buffer in wire])
    rebuilt: dict[str, torch.Tensor] = {}
    offset = 0
    for name, dtype_name, shape in zip(names, dtype_names, shapes, strict=True):
        dtype = getattr(torch, dtype_name)
        size = dtype.itemsize
        for extent in shape:
            size *= extent
        rebuilt[name] = flat[offset : offset + size].view(dtype).reshape(shape)
        offset += size
    assert offset == flat.numel(), (
        f"the wire carries {flat.numel()} bytes and the declaration accounts for {offset}: the engine would read "
        f"past the end of the last buffer, or leave its last bytes in the buffer it received"
    )
    return rebuilt


@pytest.mark.parametrize("buffer_size_bytes", [16, 48, 64, 4096])
@pytest.mark.parametrize("into_arena", [False, True])
def test_the_declared_chunk_is_exactly_the_bytes_the_wire_carries(buffer_size_bytes, into_arena):
    chunk = _chunk()
    if into_arena:
        wire = pack_tensors_into_arena(
            [tensor for _, tensor in chunk],
            lambda needed: torch.empty(needed, dtype=torch.uint8),
            buffer_size_bytes=buffer_size_bytes,
        )
    else:
        wire = pack_tensors([tensor for _, tensor in chunk], buffer_size_bytes=buffer_size_bytes)

    rebuilt = _rebuild_from_declaration(chunk, wire)
    for name, tensor in chunk:
        assert torch.equal(rebuilt[name], tensor.contiguous()), f"{name} does not survive its own declaration"


def test_one_tensor_past_the_buffer_budget_is_one_buffer_and_no_copy():
    """A tensor larger than the wire budget closes a group alone, so it is never split, copied or dropped."""
    tensor = torch.arange(64, dtype=torch.bfloat16).reshape(8, 8)
    chunk = [("big.weight", tensor)]
    [wire] = pack_tensors([tensor], buffer_size_bytes=16)
    assert wire.untyped_storage().data_ptr() == tensor.untyped_storage().data_ptr()
    assert _rebuild_from_declaration(chunk, [wire])["big.weight"].shape == (8, 8)


def test_arena_staging_gives_each_tensor_its_own_aligned_slice():
    """The arena stager lays tensors end to end at offsets any dtype can view from, and a reused arena holds only the
    chunk that was just staged."""
    stager = ArenaChunkStager()
    monkeypatched = staging_module.WEIGHT_SYNC_CHUNK_BYTES
    staging_module.WEIGHT_SYNC_CHUNK_BYTES = 64
    try:
        first = stager.stage(_chunk())
        offsets = [view.storage_offset() for view in first.wire]
        assert len(set(offsets)) == len(offsets), "two views of one arena must not sit at the same offset"
        for view, (_, tensor) in zip(first.wire, _chunk(), strict=True):
            offset_bytes = view.storage_offset() * view.element_size()
            assert offset_bytes % 256 == 0, f"offset {offset_bytes} bytes is not 256-byte aligned"
            assert torch.equal(view, tensor.contiguous())

        replacement = [("z.weight", torch.full((3, 3), 7.0, dtype=torch.float32))]
        second = stager.stage(replacement)
        assert second.wire[0].untyped_storage().data_ptr() == first.wire[0].untyped_storage().data_ptr(), (
            "a chunk that fits the arena must reuse it rather than allocate per chunk"
        )
        assert torch.equal(second.wire[0], replacement[0][1].contiguous())
    finally:
        staging_module.WEIGHT_SYNC_CHUNK_BYTES = monkeypatched


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
