#!/usr/bin/env python
"""Fused-GLU gates accept what real checkpoints carry: ``ACT2FN`` instances, not ``nn.SiLU``/``nn.GELU``.
A gate against torch classes degrades every run to the eager combine while stubbed parity tests stay green."""

from functools import partial

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.activations import ACT2FN
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextExperts
from transformers.models.mistral4.configuration_mistral4 import Mistral4Config
from transformers.models.mistral4.modeling_mistral4 import Mistral4Experts

from halo.distributed.expert_parallel.families.gemma4 import EPGemma4MoELayer
from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.distributed.expert_parallel.families.roster import ep_layer_classes
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPSharedExpertsMoELayerBase
from halo.kernels import fused_glu
from halo.kernels.fused_glu import GluCombine, is_gelu_tanh_activation, is_silu_activation, resolve_fused_glu_mul
from tests.common.parallelism import single_process_ep_config

E, K, H, M = 4, 2, 8, 16


def test_silu_gate_accepts_real_checkpoint_activations():
    assert is_silu_activation(ACT2FN["silu"])  # What HF MoE modules actually carry.
    assert is_silu_activation(F.silu)
    assert is_silu_activation(nn.SiLU())
    assert not is_silu_activation(ACT2FN["gelu"])
    assert not is_silu_activation(ACT2FN["gelu_pytorch_tanh"])


def test_gelu_tanh_gate_accepts_real_checkpoint_activations():
    assert is_gelu_tanh_activation(ACT2FN["gelu_pytorch_tanh"])
    assert is_gelu_tanh_activation(nn.GELU(approximate="tanh"))
    assert not is_gelu_tanh_activation(nn.GELU())  # Exact GELU is not the tanh approximation.
    assert not is_gelu_tanh_activation(ACT2FN["silu"])


def test_resolver_maps_each_activation_to_its_own_kernel():
    """A right answer wired to the wrong kernel would change the activation silently."""
    assert resolve_fused_glu_mul(ACT2FN["silu"]) == GluCombine.silu()
    assert resolve_fused_glu_mul(ACT2FN["gelu_pytorch_tanh"]) == GluCombine.gelu_tanh()
    assert resolve_fused_glu_mul(ACT2FN["gelu"]) is None  # Exact GELU: no kernel implements it.
    assert resolve_fused_glu_mul(ACT2FN["relu"]) is None
    assert resolve_fused_glu_mul("not-callable") is None


def _real_gemma4_experts() -> Gemma4TextExperts:
    """A stand-in certifies its own assumptions; the real one builds ``act_fn`` from ``config.hidden_activation``
    and stores ``down_proj`` as ``[E, H, M]``. Parameters start ``torch.empty``."""
    config = Gemma4TextConfig(
        vocab_size=64,
        hidden_size=H,
        intermediate_size=2 * M,
        moe_intermediate_size=M,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_experts=E,
        num_experts_per_tok=K,
    )
    experts = Gemma4TextExperts(config)
    for parameter in experts.parameters():
        nn.init.normal_(parameter, std=0.02)
    return experts


def test_gemma4_layer_enables_fused_geglu_with_production_activation():
    """The layer must latch the kernel, not merely recognize the gate."""
    layer = EPGemma4MoELayer(_real_gemma4_experts(), single_process_ep_config(E)).cpu()
    assert layer._fused_glu_mul == GluCombine.gelu_tanh()


def test_gemma4_fused_combine_matches_the_eager_activation():
    """The CPU path is eager, so this pins the wiring; ``tests/gpu/kernels/test_fused_glu.py`` pins the Triton
    kernel."""
    layer = EPGemma4MoELayer(_real_gemma4_experts(), single_process_ep_config(E)).cpu()

    gate, up = torch.randn(7, M), torch.randn(7, M)
    expected = F.gelu(gate, approximate="tanh") * up
    torch.testing.assert_close(layer._glu_combine(gate, up), expected)


def test_packed_combine_follows_the_latch(monkeypatch):
    """Any other latch keeps the chunked seam rather than silently switching activation."""
    layer = EPGemma4MoELayer(_real_gemma4_experts(), single_process_ep_config(E)).cpu()
    gate_up = torch.randn(7, 2 * M)
    packed = []
    real_packed = GluCombine.packed
    monkeypatch.setattr(GluCombine, "packed", lambda self, gu: packed.append(self) or real_packed(self, gu))
    expected = F.gelu(gate_up[:, :M], approximate="tanh") * gate_up[:, M:]
    torch.testing.assert_close(layer._glu_combine_packed(gate_up), expected)
    assert packed == [GluCombine.gelu_tanh()]

    layer._fused_glu_mul = GluCombine.clamped_silu(7.0)
    torch.testing.assert_close(
        layer._glu_combine_packed(gate_up), fused_glu.clamped_silu_mul_eager(gate_up[:, :M], gate_up[:, M:], 7.0)
    )
    assert packed == [GluCombine.gelu_tanh(), GluCombine.clamped_silu(7.0)]

    chunked = []
    layer._fused_glu_mul = lambda gate, up: chunked.append(gate.shape) or F.silu(gate) * up
    torch.testing.assert_close(layer._glu_combine_packed(gate_up), F.silu(gate_up[:, :M]) * gate_up[:, M:])
    assert len(packed) == 2 and chunked == [(7, M)]


def test_real_mistral4_module_activation_passes_the_gate():
    config = Mistral4Config(
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        n_routed_experts=E,
        num_experts_per_tok=K,
    )
    assert resolve_fused_glu_mul(Mistral4Experts(config).act_fn) == GluCombine.silu()


def _families_forking_the_combine() -> list[str]:
    return [
        cls.__name__
        for cls in ep_layer_classes()
        if vars(cls).get("HF_MODULE_NAMES") and cls._glu_combine is not EPMoELayerBase._glu_combine
    ]


def test_a_family_owning_its_combine_latches_it_rather_than_forking_the_seam():
    """Overriding ``_glu_combine`` alone misreports the latch, and the packed path would skip the override. GptOss
    is outside the seam entirely."""
    forked = _families_forking_the_combine()
    assert not forked, (
        f"{forked} override _glu_combine instead of latching the combine into _fused_glu_mul, so the "
        f"construction summary reports a combine the layer does not run."
    )
    assert EPGptOssMoELayer._glu_combine_name is not EPMoELayerBase._glu_combine_name


def test_a_combine_inherited_from_an_intermediate_base_is_a_fork_too(monkeypatch):
    def clamped(self, gate, up):
        return gate * up

    monkeypatch.setattr(EPSharedExpertsMoELayerBase, "_glu_combine", clamped, raising=False)
    below = {
        cls.__name__
        for cls in ep_layer_classes()
        if vars(cls).get("HF_MODULE_NAMES") and issubclass(cls, EPSharedExpertsMoELayerBase)
    }
    assert below and set(_families_forking_the_combine()) == below


def test_base_glu_combine_name_tracks_the_latch(monkeypatch):
    """Fused when armed, ``eager`` when not and under ``HALO_FUSED_GLU=0``."""
    layer = EPGemma4MoELayer(_real_gemma4_experts(), single_process_ep_config(E)).cpu()
    monkeypatch.setattr(fused_glu, "_FUSED_GLU_ENABLED", True)
    assert layer._glu_combine_name() == "gelu_tanh"
    layer._fused_glu_mul = GluCombine.clamped_silu(7.0)
    assert layer._glu_combine_name() == "clamped_silu"
    layer._fused_glu_mul = partial(fused_glu.clamped_silu_mul_eager, limit=7.0)
    assert layer._glu_combine_name() == "clamped_silu_mul_eager"

    monkeypatch.setattr(fused_glu, "_FUSED_GLU_ENABLED", False)
    assert layer._glu_combine_name() == "eager"
    layer._fused_glu_mul = GluCombine.gelu_tanh()
    assert layer._glu_combine_name() == "eager"

    monkeypatch.setattr(fused_glu, "_FUSED_GLU_ENABLED", True)
    layer._fused_glu_mul = None
    assert layer._glu_combine_name() == "eager"


def test_gptoss_glu_combine_name_follows_the_switch(monkeypatch):
    layer = object.__new__(EPGptOssMoELayer)
    layer._gptoss_glu = GluCombine.gptoss(1.702, 7.0)
    monkeypatch.setattr(fused_glu, "_FUSED_GLU_ENABLED", True)
    assert layer._glu_combine_name() == "gptoss"
    monkeypatch.setattr(fused_glu, "_FUSED_GLU_ENABLED", False)
    assert layer._glu_combine_name() == "eager"


def _real_gemma4_mlp() -> nn.Module:
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextMLP

    config = Gemma4TextConfig(
        vocab_size=64,
        hidden_size=H,
        intermediate_size=2 * M,
        moe_intermediate_size=M,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_experts=E,
        num_experts_per_tok=K,
    )
    torch.manual_seed(0)
    return Gemma4TextMLP(config, layer_idx=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_gemma4_dense_mlp_packed_geglu_matches_eager_forward_and_backward(dtype, monkeypatch):
    """``Gemma4TextMLP`` patched via Liger uses packed ``[gate | up]`` linear + ``GluCombine.gelu_tanh().packed``,
    preserving parameter names and matching the unpatched forward and backward."""
    import copy

    from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
    from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model

    ref_mlp = _real_gemma4_mlp().to(dtype)
    fused_mlp = copy.deepcopy(ref_mlp)
    spec = next(s for s in LIGER_FAMILY_SPECS if "gemma4_text" in s.model_types)
    apply_fused_modules_to_model(fused_mlp, spec, {"geglu": True})

    # Checkpoint parameter names stay untouched.
    assert list(fused_mlp.state_dict().keys()) == list(ref_mlp.state_dict().keys())

    # Confirm the packed linear + packed GEGLU path actually fires.
    packed_calls = []
    real_packed = GluCombine.packed
    monkeypatch.setattr(GluCombine, "packed", lambda self, gu: packed_calls.append(self) or real_packed(self, gu))

    torch.manual_seed(1)
    x_ref = torch.randn(2, 5, H, dtype=dtype, requires_grad=True)
    x_fused = x_ref.detach().clone().requires_grad_(True)
    grad_out = torch.randn(2, 5, H, dtype=dtype)

    y_ref = ref_mlp(x_ref)
    y_fused = fused_mlp(x_fused)
    assert packed_calls == [GluCombine.gelu_tanh()]

    y_ref.backward(grad_out)
    y_fused.backward(grad_out)

    atol, rtol = (1e-5, 1e-5) if dtype == torch.float32 else (2e-2, 2e-2)
    torch.testing.assert_close(y_fused, y_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(x_fused.grad, x_ref.grad, atol=atol, rtol=rtol)
    for name, ref_p in ref_mlp.named_parameters():
        fused_p = dict(fused_mlp.named_parameters())[name]
        assert fused_p.grad.is_contiguous()
        torch.testing.assert_close(fused_p.grad, ref_p.grad, atol=atol, rtol=rtol)


def test_gemma4_dense_mlp_packed_geglu_autocast_fp32_master_weights():
    """Under CPU bf16 autocast with fp32 weights, gradients return in fp32 and match eager ``F.linear``."""
    import copy

    from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
    from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model

    ref_mlp = _real_gemma4_mlp().float()
    fused_mlp = copy.deepcopy(ref_mlp)
    spec = next(s for s in LIGER_FAMILY_SPECS if "gemma4_text" in s.model_types)
    apply_fused_modules_to_model(fused_mlp, spec, {"geglu": True})

    torch.manual_seed(2)
    x_ref = torch.randn(2, 4, H, dtype=torch.float32, requires_grad=True)
    x_fused = x_ref.detach().clone().requires_grad_(True)

    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        y_ref = ref_mlp(x_ref)
        y_fused = fused_mlp(x_fused)
    y_ref.float().sum().backward()
    y_fused.float().sum().backward()

    assert y_fused.dtype == y_ref.dtype == torch.bfloat16
    assert fused_mlp.gate_proj.weight.grad.dtype == torch.float32
    assert fused_mlp.up_proj.weight.grad.dtype == torch.float32
    torch.testing.assert_close(y_fused, y_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(x_fused.grad, x_ref.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(fused_mlp.gate_proj.weight.grad, ref_mlp.gate_proj.weight.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(fused_mlp.up_proj.weight.grad, ref_mlp.up_proj.weight.grad, atol=2e-2, rtol=2e-2)


def test_packed_gate_up_linear_fallbacks_and_partial_grads(monkeypatch):
    """Non-plain linears (hooks, bias, wrapped PEFT modules) and ``HALO_PACKED_GLU_LINEAR=0`` fall back cleanly,
    and partial ``requires_grad`` combinations compute exact gradients."""
    from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
    from halo.model_loading.liger.fused_modules import _can_pack_gate_up, apply_fused_modules_to_model

    mlp = _real_gemma4_mlp()
    spec = next(s for s in LIGER_FAMILY_SPECS if "gemma4_text" in s.model_types)
    apply_fused_modules_to_model(mlp, spec, {"geglu": True})
    assert _can_pack_gate_up(mlp.gate_proj, mlp.up_proj, GluCombine.gelu_tanh())

    # Env flag off
    monkeypatch.setattr(fused_glu, "_PACKED_GLU_LINEAR_ENABLED", False)
    assert not _can_pack_gate_up(mlp.gate_proj, mlp.up_proj, GluCombine.gelu_tanh())
    monkeypatch.setattr(fused_glu, "_PACKED_GLU_LINEAR_ENABLED", True)

    # Forward hook attached
    handle = mlp.gate_proj.register_forward_hook(lambda m, i, o: o)
    assert not _can_pack_gate_up(mlp.gate_proj, mlp.up_proj, GluCombine.gelu_tanh())
    handle.remove()
    assert _can_pack_gate_up(mlp.gate_proj, mlp.up_proj, GluCombine.gelu_tanh())

    # Biased linear or subclass (like PEFT LoraLayer)
    biased = nn.Linear(H, 2 * M, bias=True)
    assert not _can_pack_gate_up(biased, mlp.up_proj, GluCombine.gelu_tanh())

    class _WrappedLinear(nn.Linear):
        pass

    wrapped = _WrappedLinear(H, 2 * M, bias=False)
    assert not _can_pack_gate_up(wrapped, mlp.up_proj, GluCombine.gelu_tanh())

    # Partial requires_grad combinations on packed_gate_up_linear
    for req_x, req_g, req_u in [(True, False, False), (False, True, False), (False, False, True), (False, True, True)]:
        torch.manual_seed(3)
        x = torch.randn(3, H, requires_grad=req_x)
        gw = torch.randn(2 * M, H, requires_grad=req_g)
        uw = torch.randn(2 * M, H, requires_grad=req_u)
        out = fused_glu.packed_gate_up_linear(x, gw, uw)
        expected = torch.cat((F.linear(x, gw), F.linear(x, uw)), dim=-1)
        torch.testing.assert_close(out, expected)
        grad_out = torch.randn_like(out)
        inputs = [t for t, req in ((x, req_x), (gw, req_g), (uw, req_u)) if req]
        got_grads = torch.autograd.grad(out, inputs, grad_out)
        ref_grads = torch.autograd.grad(expected, inputs, grad_out)
        for g, r in zip(got_grads, ref_grads, strict=True):
            torch.testing.assert_close(g, r)


def test_grouped_mm_saves_only_tensors_needed_for_backward(monkeypatch):
    """``_GroupedMMFunction`` skips saving ``mat_a`` when weights are frozen and skips ``mat_b`` when input is."""
    from halo.kernels import grouped_mm as gmm_mod

    saved_records: list[tuple] = []

    class _FakeCtx:
        def __init__(self, needs):
            self.needs_input_grad = needs

        def save_for_backward(self, *tensors):
            saved_records.append(tensors)

    monkeypatch.setattr(gmm_mod.F, "grouped_mm", lambda a, b, offs=None: a)
    a, b, offs = torch.randn(4, 8), torch.randn(2, 8, 8), torch.tensor([2, 4], dtype=torch.int32)

    for needs, expect_a, expect_b in [
        ((True, False, False), False, True),
        ((False, True, False), True, False),
        ((True, True, False), True, True),
        ((False, False, False), False, False),
    ]:
        saved_records.clear()
        gmm_mod._GroupedMMFunction.forward(_FakeCtx(needs), a, b, offs)
        sa, sb, so = saved_records[0]
        assert (sa is not None) == expect_a
        assert (sb is not None) == expect_b
        assert so.dtype == torch.int32


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
