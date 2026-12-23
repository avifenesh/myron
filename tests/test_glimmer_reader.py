"""Regression: the Glimmer Tether reader op is Glimmer's own attention read (needs the target and records).

Set GLIMMER_AFFINE (myron affine checkpoint dir) and GLIMMER_NATIVE_RECORDS (glob of records with gn_* fields)
on a CUDA box; skipped elsewhere."""
import glob
import os

import pytest

torch = pytest.importorskip("torch")


@pytest.mark.skipif(not (torch.cuda.is_available() and os.environ.get("GLIMMER_AFFINE") and os.environ.get("GLIMMER_NATIVE_RECORDS")),
                    reason="needs CUDA, the Glimmer affine checkpoint and native records")
def test_glimmer_reader_reproduces_the_layer_read():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "tether"))
    from glimmer_reader_check import check

    res = check(os.environ["GLIMMER_AFFINE"], sorted(glob.glob(os.environ["GLIMMER_NATIVE_RECORDS"])), 4, torch.device("cuda"))
    for layer, r in res.items():
        assert r["cos_mean"] >= 0.9999, (layer, r)
