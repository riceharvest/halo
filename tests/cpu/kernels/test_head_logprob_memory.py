#!/usr/bin/env python
"""The chunked head's peak memory against the full-logits path's, at a 200k vocabulary.

Peak resident memory is the only measure a CPU run can take of this: torch's CPU tensors come from its own allocator,
so ``tracemalloc`` never sees them, and there is no ``max_memory_allocated`` without a device. Each side therefore runs
in a subprocess of its own, and the claim is a rate, not a constant: widening the vocabulary adds several ``[rows, V]``
fp32 planes to the full path (the logits, the log-softmax it saves, the gradient) and only the ``[V, H]`` weight
gradient to the sweep, whose working set is one ``SEQ_TILE × VOCAB_TILE`` tile.
"""

import functools
import os
import pathlib
import subprocess
import sys
import textwrap

import pytest

_ROWS, _HIDDEN, _SMALL_VOCAB, _LARGE_VOCAB = 256, 32, 65536, 202000
_ROOT = pathlib.Path(__file__).resolve().parents[3]

_PROBE = textwrap.dedent(
    """
    import resource, sys, torch
    from halo.kernels.head_logprobs import chunked_head_logprobs

    mode, rows, vocab, hidden = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    torch.manual_seed(0)
    torch.set_num_threads(4)
    head = torch.randn(rows, hidden, requires_grad=True)
    weight = torch.randn(vocab, hidden, requires_grad=True)
    targets = torch.randint(0, vocab, (rows,))
    upstream = torch.randn(rows)
    if mode == "import":
        print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        raise SystemExit(0)
    if mode == "dense":
        logits = head @ weight.t()
        logps = torch.log_softmax(logits, -1).gather(1, targets.unsqueeze(-1)).squeeze(-1)
    elif mode == "chunked":
        logps = chunked_head_logprobs(head, weight, targets, None, 1.0)[0]
    else:
        logps, entropy = chunked_head_logprobs(
            head, weight, targets, None, 1.0, compute_entropy=True, entropy_requires_grad=True
        )
        logps = logps + 0.01 * entropy.sum(-1)
    (logps * upstream).sum().backward()
    print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    """
)


@functools.cache
def _peak(mode: str, vocab: int) -> int:
    """Bytes a subprocess's resident set reached, and nothing of this process's own."""
    finished = subprocess.run(
        [sys.executable, "-c", _PROBE, mode, str(_ROWS), str(vocab), str(_HIDDEN)],
        capture_output=True,
        text=True,
        check=True,
        cwd=_ROOT,
        # The interpreter finds the checkout by the path it is given, not by where this test happens to run from.
        env=os.environ | {"PYTHONPATH": str(_ROOT)},
    )
    # ru_maxrss is KiB on Linux.
    return int(finished.stdout.split()[-1]) * 1024


def _above_import(mode: str, vocab: int) -> int:
    return _peak(mode, vocab) - _peak("import", vocab)


def _plane_growth() -> int:
    """What one more ``[rows, V]`` fp32 plane costs between the two vocabularies."""
    return _ROWS * (_LARGE_VOCAB - _SMALL_VOCAB) * 4


pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="ru_maxrss is KiB on Linux alone")


def test_the_full_vocab_path_holds_several_planes_the_sweep_does_not():
    # The reference side, so the sweep's flatness below cannot pass by measuring a loop that never allocated. How many
    # planes the full path reaches is an allocator's business (two measured runs read 2.2 and 4.0), so this only
    # asserts that a plane or two of the widening is unmistakably there.
    dense_growth = _above_import("dense", _LARGE_VOCAB) - _above_import("dense", _SMALL_VOCAB)
    assert dense_growth >= 1.5 * _plane_growth(), (
        f"the full-logits path grew {dense_growth / 2**20:.0f} MiB over a {_plane_growth() / 2**20:.0f} MiB plane, "
        f"so this shape cannot tell the two paths apart"
    )


@pytest.mark.parametrize("mode", ["chunked", "chunked_entropy"], ids=["log_probs", "entropy_bonus"])
def test_a_wider_vocabulary_adds_no_plane_to_the_sweep(mode):
    # 65,536 is Muse Glimmer's neighbourhood and 202,000 Gemma 4's: three times the plane, and the sweep's peak must
    # not follow it. The entropy bonus rides the same tiles, so training through it costs no vocabulary either.
    growth = _above_import(mode, _LARGE_VOCAB) - _above_import(mode, _SMALL_VOCAB)
    assert growth <= _plane_growth() / 3, (
        f"{mode} grew {growth / 2**20:.0f} MiB for a {_plane_growth() / 2**20:.0f} MiB wider plane, "
        f"which is more than the [V, H] weight gradient and its tiles"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
