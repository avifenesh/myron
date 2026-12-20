import pytest
import torch

from myron.quant.flash import _unpack, compact, decode, project, select
from myron.quant.flash_resident import describe, encode_rows, partition, trim


def _decode_rows(encoded, width, group):
    if encoded.shape[-1] == width:
        return encoded
    if group == 128:
        values = encoded[..., :width // 2].reshape(-1, 64)
        base = encoded[..., width // 2:].reshape(-1, 1)
        return (torch.cat((values & 15, values >> 4), -1) + base).reshape(*encoded.shape[:-1], width)
    rows = encoded.reshape(-1, 1 + group // 2)
    return (_unpack(rows[:, :-1]) + rows[:, -1:]).reshape(*encoded.shape[:-1], width)


def test_delta_range_and_unchanged_fallback():
    x = torch.arange(48).remainder(16).byte().repeat(3, 1) + 100
    assert encode_rows(x, 48).shape == (3, 25)
    assert torch.equal(_decode_rows(encode_rows(x, 48), 48, 48), x)
    x[1, -1] += 1
    assert encode_rows(x, 48) is x


def test_asymmetric_layers_match_unsharded_experts():
    rng = torch.Generator().manual_seed(1220)

    def random(rows, cols, scale=False):
        return torch.randint(117 if scale else 0, 121 if scale else 256,
                             (rows, cols), dtype=torch.uint8, generator=rng)

    banks = []
    for width in (768, 1024, 1536):
        bank = (random(width, 768), random(width, 48, True),
                random(1536, width // 2), random(1536, width // 32, True))
        bank[2][:, :110] = 0x88
        bank[2][0, 10] = 0x81
        bank[2][1, 20] = 0x18
        banks.append(bank)
    banks.append(compact(banks[-1], select(torch.rand(1536, generator=rng), 1024)))
    with pytest.raises(ValueError, match="share"):
        partition(banks, 57)
    result = partition(banks, 55)
    parts = describe(result)
    assert sum(parts[0]["widths"]) > sum(parts[1]["widths"])
    x = torch.randn((7, 1536), generator=rng)
    for i, bank in enumerate(banks):
        assert torch.allclose(project(x, bank), project(x, trim(bank)), atol=1e-6, rtol=1e-5)
        halves = []
        for rank, piece in enumerate(result):
            a, b = piece["offsets"][i:i+2].tolist()
            assert b - a == parts[rank]["widths"][i] and (b - a) % 128 == 0
            su = _decode_rows(piece["up_scale"][a:b], 48, 48)
            sd = _decode_rows(piece["down_scale"][i], 1536, 128).T
            down = piece["down"][a//128:b//128].transpose(0, 1).flatten(1)
            halves.append((piece["up"][a:b], su, down, sd, piece["groups"][a:b]))
        target = trim(bank)
        assert torch.equal(torch.cat([decode(*h[:2]) for h in halves]), decode(*target[:2]))
        assert torch.equal(torch.cat([decode(*h[2:]) for h in halves], 1), decode(*target[2:]))
        torch.testing.assert_close(sum(project(x, h) for h in halves), project(x, bank), atol=1e-6, rtol=1e-5)
