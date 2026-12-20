"""Mistral 5 Flash: compact paired MXFP4 projections without rounding retained weights.

An expert reads 1536 latent channels. Its 7168 intermediate channels are
independent until w2. The w2 exponent belongs to the *source* group of 32:
moving its nibbles alone would silently change their values.
"""
from __future__ import annotations

import torch
from torch import Tensor

REVISION = "5941d164b2d55751022d52304750b9878eafac29"
MODEL = "mistralai/NemoChonk-Flash-422B-A24B-Preview"
WIDTH = 7168
LATENT = 1536
EXPERTS = 512
PARTS = ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale")
LEVELS = (0., .5, 1., 1.5, 2., 3., 4., 6.)
# TTGAI's 1xB300 card, original (unfused) sublayer numbers.
UNIFORM = dict(zip((5, 7, 9, 12, 14, 16, 19, 21, 23, 26, 28, 30, 33, 35, 37, 40),
                   (2560, 5248, 6144, 1920, 5760, 1792, 4224, 2304, 3712, 3328, 3072, 4224, 6656, 6656, 6272, 7040)))


def clamped_relu2(x: Tensor) -> Tensor:
    # Mistral's moe.py rounds the clamped value before squaring.
    return (16 * torch.tanh(x.float() / 16)).to(x.dtype).relu().square()


def _unpack(x: Tensor) -> Tensor:
    return torch.stack((x & 15, x >> 4), -1).flatten(-2)


def _pack(x: Tensor) -> Tensor:
    return x[..., ::2] | (x[..., 1::2] << 4)


def decode(codes: Tensor, scales: Tensor, groups: Tensor | None = None) -> Tensor:
    """Independent matrix decode, including signed zero. Inputs may have a batch axis."""
    if codes.dtype != torch.uint8 or scales.dtype != torch.uint8 or codes.shape[:-1] != scales.shape[:-1]:
        raise ValueError("expected matching packed uint8 rows")
    if (scales == 255).any():
        raise ValueError("reserved E8M0 exponent")
    lut = torch.tensor(LEVELS + tuple(-x for x in LEVELS), device=codes.device)
    values = lut[_unpack(codes).long()]
    factors = torch.exp2(scales.float() - 127)
    if groups is None:
        return (values.unflatten(-1, (-1, 32)) * factors.unsqueeze(-1)).flatten(-2)
    if groups.shape != values.shape[:-2] + values.shape[-1:]:
        raise ValueError("one source group per retained column required")
    return values * factors.gather(-1, groups.long().unsqueeze(-2).expand_as(values))


def validate(bank: tuple[Tensor, ...]) -> None:
    w1, s1, w2, s2 = bank
    width, latent = w1.shape[-2], w2.shape[-2]
    batch = w1.shape[:-2]
    shapes = [(width, latent // 2), (width, latent // 32), (latent, width // 2), (latent, width // 32)]
    if (not width or width > 8192 or width % 32 or not latent or latent % 32
            or any(t.dtype != torch.uint8 or t.shape != batch + shape for t, shape in zip(bank, shapes))):
        raise ValueError("invalid paired MXFP4 shapes")
    if (s1 == 255).any() or (s2 == 255).any():
        raise ValueError("reserved E8M0 exponent")


def energy(bank: tuple[Tensor, ...]) -> Tensor:
    """ReLU² output-energy proxy under isotropic inputs, one score per hidden channel.

    Squared norms are accumulated in fp32. Form their product in fp64:
    the fourth power of an early layer's row norm can underflow in fp32.
    """
    validate(bank)
    up, su, down, sd = bank
    row = decode(up, su).square_().sum(-1).double()
    col = decode(down, sd).square_().sum(-2).double()
    score = row.square() * col
    if not torch.isfinite(score).all() or (score.sum(-1) <= 0).any():
        raise ValueError("invalid expert energy")
    return score


def select(scores: Tensor, width: int) -> Tensor:
    if width < 1 or width > scores.shape[-1] or width % 32:
        raise ValueError("invalid compact width")
    return scores.argsort(dim=-1, descending=True, stable=True)[..., :width].sort().values


def compact(bank: tuple[Tensor, ...], ids: Tensor) -> tuple[Tensor, ...]:
    """Keep channels in source order. W2's original scale table stays intact."""
    validate(bank)
    up, su, down, sd = bank
    if (ids.shape[:-1] != up.shape[:-2] or ids.dtype != torch.long or not ids.shape[-1]
            or ids.shape[-1] % 32 or (ids[..., 1:] <= ids[..., :-1]).any()
            or (ids[..., 0] < 0).any() or (ids[..., -1] >= up.shape[-2]).any()):
        raise ValueError("expected ordered unique aligned channel selections")

    def rows(x):
        return x.gather(-2, ids.unsqueeze(-1).expand(*ids.shape, x.shape[-1]))

    cols = ids.unsqueeze(-2).expand(*down.shape[:-1], ids.shape[-1])
    codes = _pack(_unpack(down).gather(-1, cols))
    return rows(up), rows(su), codes, sd, (ids // 32).byte()


def project(x: Tensor, bank: tuple[Tensor, ...]) -> Tensor:
    """Reference forward, with or without a source group map."""
    up, su, down, sd, *groups = bank
    h = clamped_relu2(x @ decode(up, su).to(x.dtype).mT)
    return h @ decode(down, sd, *groups).to(x.dtype).mT


def widths(scores: Tensor, tolerance: float, alignment: int = 256) -> Tensor:
    """Smallest TP2-aligned width meeting an individual relative energy limit."""
    n = scores.shape[-1]
    if alignment < 1 or n % alignment or not 0 <= tolerance < 1:
        raise ValueError("invalid alignment or tolerance")
    if not torch.isfinite(scores).all() or (scores < 0).any() or (scores.sum(-1) <= 0).any():
        raise ValueError("invalid channel energy")
    tail = scores.sort().values.double().cumsum(-1)
    removable = (tail <= tolerance * tail[..., -1:]).sum(-1)
    return n - (removable // alignment * alignment).clamp_max(n - alignment)


def split(bank: tuple[Tensor, ...], rank: int) -> tuple[Tensor, ...]:
    """TP2 channel split. The compact w2 scale table is shared across both partitions."""
    up, su, down, sd, *groups = bank
    if rank not in (0, 1) or up.shape[-2] % 256:
        raise ValueError("expected TP2 with 128-aligned halves")
    pair = up.chunk(2, -2)[rank], su.chunk(2, -2)[rank], down.chunk(2, -1)[rank]
    if groups:
        return (*pair, sd, groups[0].chunk(2, -1)[rank])
    return (*pair, sd.chunk(2, -1)[rank])


def curve(bank: tuple[Tensor, ...]) -> tuple[Tensor, Tensor]:
    """Discarded energy and exact compressed bytes at each TP2 width, including side tables.

    Full-width projections split on scale boundaries. Narrow projections
    share the original down scale table, charged twice in the fit test.
    """
    scores = energy(bank)
    order = scores.argsort(dim=-1, descending=True, stable=True)
    n, k = bank[0].shape[-2], bank[2].shape[-2]
    kept = torch.arange(256, n + 1, 256, device=scores.device)
    tail = scores.gather(-1, order).flip(-1).double().cumsum(-1)
    loss = torch.nn.functional.pad(tail, (1, 0))[..., n - kept] / tail[..., -1:]
    su, sd = bank[1], bank[3]
    up_flags = (su.amax(-1) - su.amin(-1) > 15).long().gather(-1, order)
    down_flags = (sd.amax(-1) - sd.amin(-1) > 15).long().sum(-1, keepdim=True)
    up = kept * (k // 64 + 1) + up_flags.cumsum(-1)[..., kept - 1] * (k // 64 + 4)
    down = k * (n // 64 + 1) + down_flags * (n // 64 + 4)
    size = kept * k + up + down * (1 + (kept < n).long()) + kept * (kept < n)
    return loss, size


def allocate(loss: Tensor, size: Tensor, budget: int, max_loss: float = 1e-8) -> tuple[Tensor, float]:
    """Minimize the worst relative tail across all experts under one byte limit."""
    if (size.shape != loss.shape or loss.ndim != 2 or not torch.isfinite(loss).all()
            or (loss < 0).any() or (size <= 0).any() or (loss[:, -1] != 0).any()):
        raise ValueError("invalid rate curves")

    def solve(limit):
        # A very small saving may not cover the second scale table.
        cost = size.masked_fill(loss > limit, torch.iinfo(torch.int64).max)
        values, index = cost.min(-1)
        return int(values.sum()), index

    if solve(max_loss)[0] > budget:
        raise ValueError(f"budget requires more than {max_loss:g} worst expert energy loss")
    values = loss[loss <= max_loss].unique(sorted=True)
    lo, hi = 0, len(values) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if solve(values[mid])[0] <= budget:
            hi = mid
        else:
            lo = mid + 1
    total, index = solve(values[lo])
    # Spend leftover bytes on the largest remaining tails, resolving ties by expert ID.
    order = loss.gather(1, index[:, None]).flatten().argsort(descending=True, stable=True)
    for i in order.tolist():
        j = int(index[i])
        if j == loss.shape[1] - 1:
            continue
        extra = int(size[i, j + 1] - size[i, j])
        if total + extra <= budget:
            total += extra
            index[i] += 1
    return (index + 1) * 256, float(values[lo])


def pack_scales(scales: Tensor) -> dict[str, Tensor]:
    """Lossless deltas from each row minimum with explicit high bits on wide rows."""
    if scales.ndim != 2 or scales.dtype != torch.uint8 or scales.shape[1] % 2 or (scales == 255).any():
        raise ValueError("expected even E8M0 rows")
    base = scales.amin(1, keepdim=True)
    delta = scales - base
    rows = (delta.amax(1) > 15).nonzero().flatten()
    packed = {"base": base, "low": _pack(delta & 15)}
    if len(rows):
        packed.update(rows=rows.int(), high=_pack(delta[rows] >> 4))
    return packed


def unpack_scales(packed: dict[str, Tensor]) -> Tensor:
    delta = _unpack(packed["low"])
    if "rows" in packed:
        delta[packed["rows"].long()] |= _unpack(packed["high"]) << 4
    return delta + packed["base"]


def encode_expert(bank: tuple[Tensor, ...]) -> dict[str, Tensor]:
    up, su, down, sd, *groups = bank
    out = {"w1.weight": up, "w2.weight": down}
    for key, scales in (("w1", su), ("w2", sd)):
        out.update({key + "." + k: v for k, v in pack_scales(scales).items()})
    if groups:
        out["groups"] = groups[0]
    return out


def load_expert(data: dict[str, Tensor]) -> tuple[Tensor, ...]:
    def scales(key):
        return unpack_scales({k.split(".")[1]: v for k, v in data.items() if k.startswith(key + ".")})

    bank = data["w1.weight"], scales("w1"), data["w2.weight"], scales("w2")
    return (*bank, data["groups"]) if "groups" in data else bank


_BF16_TILE = 8 * 1024 * 1024


def encode_bf16(weight: Tensor) -> dict[str, Tensor]:
    """Exact 12-bit common case: sign and mantissa, 4-bit exponent index, sparse exceptions."""
    if weight.dtype != torch.bfloat16 or weight.ndim != 2 or weight.shape[1] % 2 or weight.numel() >= 2**31:
        raise ValueError("expected a BF16 matrix with an even width and int32 offsets")
    bits = weight.contiguous().view(torch.int16)
    flat = bits.view(-1)
    counts = torch.zeros(256, device=bits.device, dtype=torch.long)
    for tile in flat.split(_BF16_TILE):
        counts += torch.bincount(((tile >> 7) & 255).byte(), minlength=256)
    if counts[255]:
        raise ValueError("nonfinite BF16 matrix")
    order = counts.argsort(descending=True, stable=True)
    if int(counts[order[16:]].sum()) * 5 + 16 >= weight.numel() // 2:
        return {"raw": weight}
    inverse = order.argsort().byte()
    sm = torch.empty_like(flat, dtype=torch.uint8)
    packed = sm.new_empty(flat.numel() // 2)
    offsets, exceptions = [], []
    for start in range(0, flat.numel(), _BF16_TILE):
        tile = flat[start:start + _BF16_TILE]
        exp = ((tile >> 7) & 255).byte()
        codes = inverse[exp.long()]
        pos = (codes >= 16).nonzero().flatten()
        offsets.append((pos + start).int())
        exceptions.append(exp[pos])
        sm[start:start + len(tile)] = (tile & 127) | ((tile >> 8) & 128)
        packed[start // 2:(start + len(tile)) // 2] = _pack(codes & 15)
    return dict(significand=sm.view_as(bits), exponents=packed.view(bits.shape[0], -1),
                table=order[:16].byte(), offsets=torch.cat(offsets), exceptions=torch.cat(exceptions))


def decode_bf16(data: dict[str, Tensor]) -> Tensor:
    if "raw" in data:
        return data["raw"]
    sm = data["significand"].flatten()
    out = torch.empty_like(sm, dtype=torch.int16)
    for i, codes in enumerate(data["exponents"].flatten().split(_BF16_TILE // 2)):
        start = i * _BF16_TILE
        section = slice(start, start + 2 * len(codes))
        tile = sm[section].short()
        exp = data["table"][_unpack(codes).long()]
        out[section] = (tile & 127) | ((tile & 128) << 8) | (exp.short() << 7)
    idx = data["offsets"].long()
    out[idx] = (out[idx] & ~0x7F80) | (data["exceptions"].short() << 7)
    return out.view_as(data["significand"]).view(torch.bfloat16)
