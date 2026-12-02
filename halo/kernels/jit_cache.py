"""JIT kernel caches (FA4's CuTe DSL, Triton) anchored on a persistent volume, the CuTe DSL warning filter, the
Liger implementations pinned because of the CuTe DSL calling convention the toolkit turns on, and the device window
of Liger's SM100 CuTe-DSL fused head loss."""

from __future__ import annotations

import logging
import os
import tempfile
import warnings

import torch

logger = logging.getLogger(__name__)

# Liger's CuTe DSL RoPE, auto-selected at production shapes, caches one TMA handle per shape and swaps its data pointer
# per call; under CUTE_DSL_ENABLE_TVM_FFI the launch passes the tensor the handle was built from, so from the second
# same-shape launch at the latest, backward included, it rotates a stale buffer.
_PINNED_LIGER_IMPLS = {"rope": "nvidia-triton"}

# B200 and B300. Liger's 2-SM CuTe-DSL fused linear cross-entropy admits (10, 0) and nothing else, so on a B300 its
# forward raises and the loss stays on Triton; the tile it is built from is Blackwell's either way.
_SM100_CAPABILITIES = frozenset({(10, 0), (10, 3)})
# The Liger op, under the dispatch name and the legacy backend spelling of its implementation selector.
_FLCE_IMPL_VARS = ("LIGER_KERNEL_IMPL_FUSED_LINEAR_CROSS_ENTROPY", "LIGER_KERNEL_BACKEND_FUSED_LINEAR_CROSS_ENTROPY")
_CUTEDSL_IMPL_NAMES = frozenset({"nvidia-cutedsl", "cutedsl"})


def silence_cute_dsl_deprecations() -> None:
    """Each FA4 compile re-emits the ``DeprecationWarning`` under a fresh warning registry."""
    warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"cutlass(\.|$)")


def _accepts_writes(path: str) -> bool:
    path = os.path.abspath(path)
    while not os.path.lexists(path):
        path = os.path.dirname(path)
    return os.path.isdir(path) and os.access(path, os.W_OK | os.X_OK)


def anchor_jit_cache_dir(var: str, subdir: str) -> None:
    """Point ``var`` at ``HF_HOME/subdir`` (else the temp dir) unless set; defaults die with a ``--rm`` container."""
    if os.environ.get(var, "").strip():
        return
    # A blank value, as an ``--env-file`` line exports it, would otherwise read as the cwd.
    os.environ.pop(var, None)
    hf_home = os.environ.get("HF_HOME")
    anchor = os.path.join(hf_home, subdir) if hf_home else None
    if anchor is not None and _accepts_writes(anchor):
        os.environ[var] = anchor
        return
    try:
        fallback = os.path.join(tempfile.gettempdir(), subdir)
    except FileNotFoundError:  # no usable temp dir at all
        fallback = None
    if fallback is not None and _accepts_writes(fallback):
        if anchor is not None:
            logger.warning("%s is not writable, so %s falls back to %s.", anchor, var, fallback)
        os.environ[var] = fallback
        return
    tried = [anchor] if anchor is not None else []
    tried.append(fallback if fallback is not None else "no usable temp dir")
    logger.warning(
        "No writable location for %s (tried %s), so it is left to the library default.", var, ", ".join(tried)
    )


def pin_liger_impls() -> None:
    """Through ``LIGER_KERNEL_IMPL_<OP>``, read ahead of every global setting. A value naming that implementation is
    kept; any other, in that variable or its legacy ``LIGER_KERNEL_BACKEND_<OP>`` spelling, raises."""
    for op, impl in _PINNED_LIGER_IMPLS.items():
        accepted = (impl, impl.split("-", 1)[1])
        pinned_var = f"LIGER_KERNEL_IMPL_{op.upper()}"
        for var in (pinned_var, f"LIGER_KERNEL_BACKEND_{op.upper()}"):
            chosen = os.environ.get(var)
            if chosen and chosen not in accepted:
                raise ValueError(
                    f"{var}={chosen} selects a Liger {op} implementation the toolkit does not run: it pins {op} "
                    f"to {impl}, since the CuTe DSL RoPE returns wrong results under CUTE_DSL_ENABLE_TVM_FFI. "
                    f"Unset {var}."
                )
        if not os.environ.get(pinned_var):
            os.environ[pinned_var] = impl


def admit_sm100_fused_linear_cross_entropy() -> bool:
    """Widen the device window of Liger's 2-SM CuTe-DSL fused linear cross-entropy from (10, 0) to Blackwell's 10.x, so a
    B300 runs it instead of raising into Triton. Returns whether the window was widened.

    Only where the caller asked Liger for that implementation through its own selector: it is a different kernel with
    its own numerics, it compiles at first use (the caller warms it, as anything else), and it is admitted here without a
    measurement on the device it now runs on — a run that turns it on owes the row that compares it with the base.
    """
    if not any((os.environ.get(var) or "").strip() in _CUTEDSL_IMPL_NAMES for var in _FLCE_IMPL_VARS):
        return False
    try:
        # The CuTe DSL is optional and heavy: only the selection that asks for it imports it.
        from liger_kernel.ops.cutedsl.ops import fused_linear_cross_entropy as flce  # noqa: PLC0415
        from liger_kernel.utils import infer_device_arch  # noqa: PLC0415
    except ImportError:  # the CuTe DSL is optional, and Liger reports a selection of it that is missing
        return False
    if getattr(flce, "_halo_sm100_window", False):
        return True

    def _native_sm100_supported(tensor) -> bool:
        """Liger's own predicate, whose capability test was `== (10, 0)`; every other clause is its."""
        if tensor.device.type != "cuda":
            return False
        device_id = tensor.device.index if tensor.device.index is not None else torch.cuda.current_device()
        return (
            infer_device_arch(device_id) == "blackwell"
            and torch.cuda.get_device_capability(tensor.device) in _SM100_CAPABILITIES
        )

    flce._native_sm100_supported = _native_sm100_supported
    flce._halo_sm100_window = True
    return True


def ensure_fa4_kernel_cache_env() -> None:
    """Must run before the first ``import flash_attn.cute``, which reads the environment. Idempotent."""
    silence_cute_dsl_deprecations()
    os.environ.setdefault("FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED", "1")
    os.environ.setdefault("CUTE_DSL_ENABLE_TVM_FFI", "1")
    pin_liger_impls()
    anchor_jit_cache_dir("FLASH_ATTENTION_CUTE_DSL_CACHE_DIR", "flash_attn_cute_dsl_cache")
