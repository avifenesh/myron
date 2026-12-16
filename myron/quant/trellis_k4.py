"""Opt-in, stream-local EXL3 K4 MUL1 search for the batched expert encoder.

The scale grid and blocked feedback follow ExLlamaV3 1.7.4 (MIT, see
EXLLAMAV3-LICENSE.txt). Route these two loops through a local callable
instead of changing ExLlama's module globals in a running process.
"""

import ctypes
from pathlib import Path

import torch
from exllamav3.modules.quant.exl3_lib import quantize as q


class K4Search:
    """One workspace per CUDA stream. Reuse it across batches on that stream."""

    def __init__(self, library: str | Path):
        self.device = torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.get_device_capability(self.device) != (12, 0):
            raise ValueError("the experimental K4 kernel requires SM120")
        self.slots = torch.cuda.get_device_properties(self.device).multi_processor_count
        self.stream = torch.cuda.current_stream(self.device)
        self.library = Path(library).resolve(strict=True)
        self._fn = ctypes.CDLL(str(self.library)).drinkme_k4_mul1_v1
        self._fn.argtypes = [ctypes.c_void_p] * 5 + [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self._fn.restype = ctypes.c_int
        self.history = torch.empty((self.slots, 256, 2048), dtype=torch.uint8, device=self.device)
        self._invalid = torch.zeros((), dtype=torch.int32, device=self.device)
        self.calls = self.rows = 0

    def _require_stream(self):
        if torch.cuda.current_stream() != self.stream:
            raise ValueError("use a separate K4Search for each CUDA device and stream")

    def __call__(self, tiles, args):
        """Return reconstructed tiles and 16-bit windows. Check before committing."""
        if args["K"] != 4 or q.quant_codebook(args) != (False, True):
            raise ValueError("K4Search accepts only four-bit MUL1 tiles")
        self._require_stream()
        if (
            tiles.device != self.device
            or tiles.dtype != torch.float32
            or tiles.layout != torch.strided
            or tiles.ndim != 2
            or tiles.shape[1] != 256
            or len(tiles) >= 2**31
        ):
            raise ValueError("expected CUDA float32 [tiles, 256] on the workspace device")
        x = tiles.contiguous()
        y = torch.empty_like(x)
        c = torch.empty_like(x, dtype=torch.int16)
        if len(x):
            status = self._fn(
                x.data_ptr(),
                y.data_ptr(),
                c.data_ptr(),
                self.history.data_ptr(),
                self._invalid.data_ptr(),
                len(x),
                self.slots,
                self.stream.cuda_stream,
            )
            if status:
                raise RuntimeError(f"K4 search failed with CUDA status {status}")
            self.calls += 1
            self.rows += len(x)
        return y, c

    def check(self):
        """Read the sticky failure bits once per projection, never once per diagonal."""
        self._require_stream()
        failure = self._invalid.item()
        if failure:
            raise FloatingPointError(f"nonfinite K4 cost or broken ring (flags={failure})")

    def scales(self, samples, args):
        """Coarse 10-point search, then 5 points and a parabolic refinement."""

        def losses(groups, grids):
            # Do not change the order or shape of a sample's FP32 reduction.
            jobs = [(group, scale) for group, grid in zip(groups, grids, strict=True) for scale in grid]
            result = samples[0].new_empty(len(jobs))
            start = 0
            while start < len(jobs):
                end, count = start, 0
                while end < len(jobs):
                    n = len(jobs[end][0])
                    if end > start and count + n > 65536:
                        break
                    count += n
                    end += 1
                values, _ = self(torch.cat([x * s for x, s in jobs[start:end]]), args)
                offset = 0
                for i in range(start, end):
                    sample, scale = jobs[i]
                    part = values[offset : offset + len(sample)]
                    result[i] = (part / scale - sample).square().mean()
                    offset += len(sample)
                start = end
            return result.view(len(groups), -1)

        coarse = [0.1 + 0.2 * i for i in range(10)]
        first = losses([x[::3] for x in samples], [coarse] * len(samples))
        step = 0.075
        fine = [[coarse[j] + step * i for i in range(-2, 3)] for j in first.argmin(1).tolist()]
        errors = losses(samples, fine).tolist()
        self.check()
        scales = []
        for grid, row in zip(fine, errors, strict=True):
            j = min(range(5), key=row.__getitem__)
            offset = 0.0
            if 0 < j < 4:
                left, mid, right = row[j - 1 : j + 2]
                curvature = left - 2.0 * mid + right
                if curvature > 0:
                    offset = max(-0.5, min(0.5, 0.5 * (left - right) / curvature))
            scales.append(max(0.01, grid[j] + offset * step))
        return scales

    def ldlq(self, weights, factor, args):
        """Encode down projections on the caller's stream with 128-row feedback."""
        b, k, n = weights.shape
        if k % 128 or n % 128 or factor.shape != (b, k, k):
            raise ValueError("expected aligned weights and a matching square factor")
        perm = q.tensor_core_perm(weights.device)
        inv = q.tensor_core_perm_i(weights.device)
        cache = torch.zeros_like(weights, memory_format=torch.contiguous_format)
        output = torch.empty_like(cache)
        ids = torch.empty((b, k // 16, n // 16, 256), dtype=torch.int16, device=self.device)
        for end in range(k, 0, -128):
            start = end - 128
            for i in range(end - 16, start - 1, -16):
                j = i + 16
                error = weights[:, j:end] - output[:, j:end]
                comp = torch.baddbmm(cache[:, i:j], factor[:, j:end, i:j].mT, error)
                rows = weights[:, i:j] + comp
                tiles = rows.reshape(b, 16, n // 16, 16).transpose(1, 2).reshape(-1, 256)
                values, codes = self(tiles[:, perm], args)
                decoded = values[:, inv].reshape(b, n // 16, 16, 16)
                output[:, i:j] = decoded.transpose(1, 2).reshape(b, 16, n)
                ids[:, i // 16] = codes.view(b, n // 16, 256)
            cache.baddbmm_(factor[:, start:end].mT, weights[:, start:end] - output[:, start:end])
        return output, ids
