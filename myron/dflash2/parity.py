"""Parity of myron.dflash2.model against the z-lab reference dump (memra tools/dflash2_oracle.py).

usage: python -m myron.dflash2.parity <export_dir> <oracle.npz>
Bars as memra's dflash2_parity gate: rel-to-max < 2e-3 on f32 stages, selector path exact.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

from .model import D2Config, DFlash2, load_export


def rel(got: torch.Tensor, want: np.ndarray) -> float:
    w = torch.from_numpy(want).float()
    return float((got.float() - w).abs().max() / w.abs().max().clamp(min=1e-20))


def main() -> int:
    export, npz = sys.argv[1], sys.argv[2]
    from safetensors.torch import load_file

    cfg = D2Config.from_json(Path(export) / "config.json")
    m = DFlash2(cfg).float().eval()
    load_export(m, load_file(str(Path(export) / "model.safetensors")))
    d = np.load(npz)
    ok = True

    def gate(name, got, want, bar=2e-3):
        nonlocal ok
        r = rel(got, want)
        good = r < bar
        ok &= good
        print(f"{name:20s} rel {r:.2e} {'PASS' if good else 'FAIL'}")

    with torch.no_grad():
        taps = torch.from_numpy(d["taps"]).float()
        noise = torch.from_numpy(d["noise"]).float()
        ctx = m.context(taps)
        gate("ctx_features", ctx, d["ctx_features"])
        a = torch.tensor([taps.shape[0]])
        out = m(ctx, noise[None], a)[0]
        gate("final", out, d["final"])
        tw = torch.from_numpy(d["taps_win"]).float()
        w0 = cfg.window
        cfg.window = 16
        out_w = m(m.context(tw), noise[None], torch.tensor([tw.shape[0]]))[0]
        cfg.window = w0
        gate("final_win", out_w, d["final_win"])
        conv = m.layers[0].attention_conv
        px, dyn = conv.prepare(torch.from_numpy(d["conv_x"]).float()[None])
        gate("conv_prepare", px[0], d["conv_prepare_out"])
        fy = conv.finish(torch.from_numpy(d["conv_y"]).float()[None], dyn)
        gate("conv_finish", fy[0], d["conv_finish_out"])
        # selector greedy chain over the seeded logits/hidden
        logits = torch.from_numpy(d["sel_logits"]).float()
        hid = torch.from_numpy(d["sel_hidden"]).float()
        unary, cand = logits.topk(cfg.top_k, -1)
        prev = int(d["anchor"][0])
        path = []
        for p in range(logits.shape[0]):
            s = m.candidate_selector.scores(hid[p:p + 1], torch.tensor([prev]), cand[p:p + 1], unary[p:p + 1])
            prev = int(cand[p, int(s.argmax())])
            path.append(prev)
        exact = path == [int(x) for x in d["sel_path"]]
        ok &= exact
        print(f"{'selector_path':20s} {'EXACT' if exact else 'DIFF'} {path} vs {list(d['sel_path'])}")
    print("PARITY", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
