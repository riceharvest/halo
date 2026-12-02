"""The Liger implementation pin (``pin_liger_impls``): the CuTe DSL RoPE is wrong after the first launch of a shape
under ``CUTE_DSL_ENABLE_TVM_FFI``, so ``LIGER_KERNEL_IMPL_ROPE`` pins Triton. And the device window of Liger's SM100
CuTe-DSL fused linear cross-entropy, which ``admit_sm100_fused_linear_cross_entropy`` widens to Blackwell's 10.x."""

import os
from types import SimpleNamespace

import pytest
import torch
from liger_kernel.backends.capability import Capability
from liger_kernel.backends.dispatch import clear_available_cache, resolve_impl
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from halo.kernels.jit_cache import (
    admit_sm100_fused_linear_cross_entropy,
    ensure_fa4_kernel_cache_env,
    pin_liger_impls,
)
from halo.model_loading.liger import dispatch
from halo.model_loading.liger.dispatch import apply_liger_kernel, sanitize_liger_config

ROPE_VAR = "LIGER_KERNEL_IMPL_ROPE"
LEGACY_ROPE_VAR = "LIGER_KERNEL_BACKEND_ROPE"


@pytest.fixture
def rope_unset(monkeypatch):
    # Set first so monkeypatch removes the pin's own write at teardown.
    for var in (ROPE_VAR, LEGACY_ROPE_VAR):
        monkeypatch.setenv(var, "unset")
        monkeypatch.delenv(var)


@pytest.fixture
def every_impl_available(monkeypatch):
    monkeypatch.setattr(Capability, "_evaluate", lambda self, device=None: (True, None))
    clear_available_cache()
    yield
    clear_available_cache()


def _sanitize() -> dict:
    return sanitize_liger_config({}, needs_ep_layers=False, model_config=CONFIG_MAPPING["qwen3"]())


def test_sanitize_pins_rope_to_triton(rope_unset):
    _sanitize()
    assert os.environ[ROPE_VAR] == "nvidia-triton"


def test_load_site_pins_rope(rope_unset, monkeypatch):
    monkeypatch.setattr(dispatch, "_run_resolved_applier", lambda *args, **kwargs: {})
    apply_liger_kernel(CONFIG_MAPPING["qwen3"]())
    assert os.environ[ROPE_VAR] == "nvidia-triton"


def test_enabling_tvm_ffi_pins_rope(rope_unset, monkeypatch, tmp_path):
    monkeypatch.setenv("FLASH_ATTENTION_CUTE_DSL_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED", "1")
    monkeypatch.setenv("CUTE_DSL_ENABLE_TVM_FFI", "1")
    ensure_fa4_kernel_cache_env()
    assert os.environ[ROPE_VAR] == "nvidia-triton"


def test_an_empty_value_is_pinned(rope_unset, monkeypatch):
    monkeypatch.setenv(ROPE_VAR, "")
    pin_liger_impls()
    assert os.environ[ROPE_VAR] == "nvidia-triton"


@pytest.mark.parametrize(
    ("var", "spelling"),
    [
        pytest.param(ROPE_VAR, "nvidia-triton", id="nvidia-triton-LIGER_KERNEL_IMPL_ROPE"),
        pytest.param(LEGACY_ROPE_VAR, "triton", id="triton-LIGER_KERNEL_BACKEND_ROPE"),
    ],
)
def test_an_explicit_triton_choice_is_kept(rope_unset, monkeypatch, var, spelling):
    monkeypatch.setenv(var, spelling)
    pin_liger_impls()
    assert os.environ[var] == spelling


@pytest.mark.parametrize(
    ("var", "spelling"),
    [
        pytest.param(ROPE_VAR, "nvidia-cutedsl", id="nvidia-cutedsl-LIGER_KERNEL_IMPL_ROPE"),
        pytest.param(LEGACY_ROPE_VAR, "cutedsl", id="cutedsl-LIGER_KERNEL_BACKEND_ROPE"),
        pytest.param(ROPE_VAR, "nvidia-cutile", id="nvidia-cutile-LIGER_KERNEL_IMPL_ROPE"),
    ],
)
def test_another_explicit_choice_raises(rope_unset, monkeypatch, var, spelling):
    monkeypatch.setenv(var, spelling)
    with pytest.raises(ValueError, match=f"{var}={spelling}"):
        _sanitize()


def test_liger_auto_selects_the_cutedsl_rope_unpinned(rope_unset, every_impl_available):
    assert resolve_impl("rope").impl_name == "nvidia-cutedsl"


def test_the_pin_resolves_rope_to_triton(rope_unset, every_impl_available):
    pin_liger_impls()
    assert resolve_impl("rope").impl_name == "nvidia-triton"


FLCE_IMPL_VAR = "LIGER_KERNEL_IMPL_FUSED_LINEAR_CROSS_ENTROPY"
LEGACY_FLCE_IMPL_VAR = "LIGER_KERNEL_BACKEND_FUSED_LINEAR_CROSS_ENTROPY"
WINDOW_FLAG = "_halo_sm100_window"


@pytest.fixture
def flce_impl_unset(monkeypatch):
    for var in (FLCE_IMPL_VAR, LEGACY_FLCE_IMPL_VAR):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def sm100_flce(monkeypatch):
    """The CuTe-DSL fused-loss module with its predicate and the shim's marker restored after the test."""
    from liger_kernel.ops.cutedsl.ops import fused_linear_cross_entropy as flce  # noqa: PLC0415 - CuTe DSL only

    monkeypatch.setattr(flce, "_native_sm100_supported", flce._native_sm100_supported)
    monkeypatch.delattr(flce, WINDOW_FLAG, raising=False)
    return flce


def _capability(monkeypatch, capability: tuple[int, int], arch: str = "blackwell"):
    """A CUDA tensor whose device reports ``capability``, without a GPU: the predicate reads only its device. Liger's
    predicate resolves ``infer_device_arch`` in its own module and the toolkit's replacement resolves it on
    ``liger_kernel.utils``, so both names are patched."""
    import liger_kernel.utils as liger_utils  # noqa: PLC0415 - patched where the predicate looks it up
    from liger_kernel.ops.cutedsl.ops import fused_linear_cross_entropy as flce  # noqa: PLC0415 - CuTe DSL only

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(liger_utils, "infer_device_arch", lambda device_id: arch)
    monkeypatch.setattr(flce, "infer_device_arch", lambda device_id: arch)
    return SimpleNamespace(device=torch.device("cuda", 0))


def test_the_sm100_window_is_left_alone_unless_the_implementation_is_asked_for(flce_impl_unset, sm100_flce):
    """Nothing here turns the CuTe-DSL fused loss on: it is Liger's own selector that does, and this only widens the
    device window of what that selection runs."""
    assert admit_sm100_fused_linear_cross_entropy() is False
    assert not hasattr(sm100_flce, WINDOW_FLAG)


@pytest.mark.parametrize(
    ("capability", "admitted"),
    [
        ((10, 0), True),  # B200, which Liger already takes
        ((10, 3), True),  # B300, the one this widens to
        ((9, 0), False),  # Hopper: no SM100 tile
        ((12, 0), False),
    ],
)
def test_the_widened_window_admits_blackwells_ten_x_only(
    flce_impl_unset, sm100_flce, monkeypatch, capability, admitted
):
    from liger_kernel.ops.cutedsl.ops import fused_linear_cross_entropy as flce  # noqa: PLC0415 - CuTe DSL only

    liger_admits = flce._native_sm100_supported(_capability(monkeypatch, capability))
    monkeypatch.setenv(FLCE_IMPL_VAR, "nvidia-cutedsl")
    assert admit_sm100_fused_linear_cross_entropy() is True
    assert flce._native_sm100_supported(_capability(monkeypatch, capability)) is admitted
    if capability != (10, 3):
        assert flce._native_sm100_supported(_capability(monkeypatch, capability)) is liger_admits, (
            "the widened window must agree with Liger's own outside the device it was widened for"
        )


def test_the_widened_window_still_refuses_a_non_blackwell_arch(flce_impl_unset, sm100_flce, monkeypatch):
    monkeypatch.setenv(FLCE_IMPL_VAR, "nvidia-cutedsl")
    admit_sm100_fused_linear_cross_entropy()
    from liger_kernel.ops.cutedsl.ops import fused_linear_cross_entropy as flce  # noqa: PLC0415 - CuTe DSL only

    assert flce._native_sm100_supported(_capability(monkeypatch, (10, 3), arch="hopper")) is False
    assert flce._native_sm100_supported(SimpleNamespace(device=torch.device("cpu"))) is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
