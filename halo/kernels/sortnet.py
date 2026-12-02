"""Superoptimized zero-bank-conflict sorting networks (widths 2, 4, 8, 16) exported from ``superopt-fleet/sortnet``.

Drop-in fixed-depth compare-exchange replacement for ``tl.sort(..., dim=1)`` on small ``K_PAD`` rows."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _stage_cmpex_2(x):
    lane = tl.arange(0, 2)
    partner = (lane ^ 1).to(tl.int32)
    p = tl.gather(x, tl.broadcast_to(partner[None, :], x.shape), axis=1)
    is_lo = tl.broadcast_to((lane == 0)[None, :], x.shape)
    return tl.where(is_lo, tl.minimum(x, p), tl.maximum(x, p))


@triton.jit
def _stage_cmpex_4(x, P: tl.constexpr, LO_MASK: tl.constexpr, HI_MASK: tl.constexpr):
    lane = tl.arange(0, 4)
    partner = ((P >> (lane * 2)) & 0x3).to(tl.int32)
    is_lo = ((LO_MASK >> lane) & 1) != 0
    is_hi = ((HI_MASK >> lane) & 1) != 0
    p = tl.gather(x, tl.broadcast_to(partner[None, :], x.shape), axis=1)
    return tl.where(
        tl.broadcast_to(is_lo[None, :], x.shape),
        tl.minimum(x, p),
        tl.where(tl.broadcast_to(is_hi[None, :], x.shape), tl.maximum(x, p), x),
    )


@triton.jit
def _sortnet_4_2d(x):
    """Exact 4-wire optimal sorting network (3 stages, 5 comparators, 0 bank conflicts)."""
    x = _stage_cmpex_4(x, 0xB1, 0x5, 0xA)
    x = _stage_cmpex_4(x, 0x4E, 0x3, 0xC)
    x = _stage_cmpex_4(x, 0xD8, 0x2, 0x4)
    return x


@triton.jit
def _stage_cmpex_8(x, P: tl.constexpr, LO_MASK: tl.constexpr, HI_MASK: tl.constexpr):
    lane = tl.arange(0, 8)
    partner = ((P >> (lane * 3)) & 0x7).to(tl.int32)
    is_lo = ((LO_MASK >> lane) & 1) != 0
    is_hi = ((HI_MASK >> lane) & 1) != 0
    p = tl.gather(x, tl.broadcast_to(partner[None, :], x.shape), axis=1)
    return tl.where(
        tl.broadcast_to(is_lo[None, :], x.shape),
        tl.minimum(x, p),
        tl.where(tl.broadcast_to(is_hi[None, :], x.shape), tl.maximum(x, p), x),
    )


@triton.jit
def _sortnet_8_2d(x):
    """Exact 8-wire superoptimized sorting network (6 stages, 19 comparators, 0 bank conflicts)."""
    x = _stage_cmpex_8(x, 0xB3E21A, 0x33, 0xCC)
    x = _stage_cmpex_8(x, 0x688FAC, 0x0F, 0xF0)
    x = _stage_cmpex_8(x, 0xDE54C1, 0x55, 0xAA)
    x = _stage_cmpex_8(x, 0xF9AB08, 0x0C, 0x30)
    x = _stage_cmpex_8(x, 0xEE9CA0, 0x0A, 0x50)
    x = _stage_cmpex_8(x, 0xF73850, 0x2A, 0x54)
    return x


@triton.jit
def _stage_cmpex_16(
    x, P0: tl.constexpr, P1: tl.constexpr, P2: tl.constexpr, LO_MASK: tl.constexpr, HI_MASK: tl.constexpr
):
    lane = tl.arange(0, 16)
    p0 = (P0 >> (tl.minimum(lane, 6) * 4)) & 0xF
    p1 = (P1 >> (tl.maximum(tl.minimum(lane - 7, 6), 0) * 4)) & 0xF
    p2 = (P2 >> (tl.maximum(lane - 14, 0) * 4)) & 0xF
    partner = tl.where(lane < 7, p0, tl.where(lane < 14, p1, p2)).to(tl.int32)
    is_lo = ((LO_MASK >> lane) & 1) != 0
    is_hi = ((HI_MASK >> lane) & 1) != 0
    p = tl.gather(x, tl.broadcast_to(partner[None, :], x.shape), axis=1)
    return tl.where(
        tl.broadcast_to(is_lo[None, :], x.shape),
        tl.minimum(x, p),
        tl.where(tl.broadcast_to(is_hi[None, :], x.shape), tl.maximum(x, p), x),
    )


@triton.jit
def _sortnet_16_2d(x):
    """Exact 16-wire superoptimized sorting network (10 stages, 63 comparators, 0 bank conflicts)."""
    x = _stage_cmpex_16(x, 0x7452301, 0xCDAB896, 0xEF, 0x5555, 0xAAAA)
    x = _stage_cmpex_16(x, 0x4761032, 0xFE98BA5, 0xDC, 0x3333, 0xCCCC)
    x = _stage_cmpex_16(x, 0x2107654, 0x98FEDC3, 0xBA, 0x0F0F, 0xF0F0)
    x = _stage_cmpex_16(x, 0xEDCBA98, 0x543210F, 0x76, 0x00FF, 0xFF00)
    x = _stage_cmpex_16(x, 0x952A480, 0xBCD361E, 0xF7, 0x08CE, 0x6710)
    x = _stage_cmpex_16(x, 0x5648120, 0xE7B9A3C, 0xFD, 0x22AA, 0x5544)
    x = _stage_cmpex_16(x, 0x8534210, 0xDBCA769, 0xFE, 0x08C8, 0x1310)
    x = _stage_cmpex_16(x, 0x5672310, 0xCD89AB4, 0xFE, 0x1334, 0x2CC8)
    x = _stage_cmpex_16(x, 0x7453210, 0xDCAB896, 0xFE, 0x0550, 0x0AA0)
    x = _stage_cmpex_16(x, 0x5634210, 0xDBC9A78, 0xFE, 0x0AA8, 0x1550)
    return x


@triton.jit
def sortnet_row_dest(dest, ROWS: tl.constexpr, K_PAD: tl.constexpr):
    """Sort each row of ``tl.reshape(dest, ROWS, K_PAD)`` ascending with a static network for ``K_PAD <= 16``."""
    mat = tl.reshape(dest, ROWS, K_PAD)
    if K_PAD == 1:
        return mat
    elif K_PAD == 2:
        return _stage_cmpex_2(mat)
    elif K_PAD == 4:
        return _sortnet_4_2d(mat)
    elif K_PAD == 8:
        return _sortnet_8_2d(mat)
    elif K_PAD == 16:
        return _sortnet_16_2d(mat)
    else:
        return tl.sort(mat, dim=1)
