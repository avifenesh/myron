import io
import json
from types import SimpleNamespace

import numpy as np
import pytest

from myron.tether.glimmer import (
    MAGIC,
    batches,
    copy_bound,
    cycle_screen,
    features,
    fit,
    overlap,
    prompts,
    resume,
    token_digest,
    unpack,
    write_batch,
)


def bits(x):
    return (x.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


def test_split_uses_only_distinct_whole_prompts_and_groups_exact_lengths():
    def lines():
        for n in range(180):
            for prompt in [f"Query {n}", f"query   {n}"]:
                yield json.dumps({"messages": [{"role": "user", "content": prompt},
                                               {"role": "assistant", "content": "ignored"}]})

    seen = []
    for split in ("train", "validation"):
        groups = prompts(lines(), lambda text: list(text.encode()), split, 3, 4, 128)
        for batch in groups:
            assert len({len(ids) for _, ids in batch}) == 1
            assert all(b"ignored" not in bytes(ids) for _, ids in batch)
            seen.extend(key for key, _ in batch)
    assert len(set(seen)) == len(seen) == 24


def test_archive_rejects_truncation_wrong_split_and_duplicate_prompts():
    def stream(groups, shift=0):
        meta = {"groups": groups, "split": "train", "batch": 1, "steps": 3}
        buf = io.BytesIO(MAGIC + json.dumps(meta).encode() + b"\n")
        buf.seek(0, 2)
        for _ in range(groups):
            h = np.arange(16).reshape(4, 4)
            write_batch(buf, {"prompts": np.array(["00000001"]), "label": bits(h[1:]), "anchor": np.arange(3),
                              "prev": bits(h[:3] + shift), "lengths": np.array([3]),
                              "token_digest": np.array(token_digest([("00000001", [9, 7])]))})
        buf.seek(0)
        return buf

    assert next(batches(stream(1), "train"))[1]["label"].shape == (3, 4)
    with pytest.raises(ValueError, match="Truncated"):
        list(batches(io.BytesIO(stream(1).getvalue()[:-3]), "train"))
    with pytest.raises(ValueError, match="split"):
        list(batches(stream(1), "validation"))
    with pytest.raises(ValueError, match="Duplicate"):
        list(batches(stream(2), "train"))
    with pytest.raises(ValueError, match="Misaligned"):
        list(batches(stream(1, 1), "train"))
    meta = {"groups": 2, "split": "train", "batch": 1, "steps": 3}
    partial = MAGIC + json.dumps(meta).encode() + b"\n" + stream(1).getvalue().split(b"\n", 2)[2]
    groups = [[("00000001", [9, 7])]]
    recovered = resume(io.BytesIO(partial), io.BytesIO(), meta, groups)
    assert recovered == [{"prompt_tokens": 2, "rows": 3, "capped": 1, "reused": True}]
    with pytest.raises(ValueError, match="settings changed"):
        resume(io.BytesIO(partial), io.BytesIO(), meta, [[("different", [1])]])
    with pytest.raises(ValueError, match="settings changed"):
        resume(io.BytesIO(partial), io.BytesIO(), meta, [[("00000001", [7, 9])]])
    with pytest.raises(ValueError, match="Truncated"):
        resume(io.BytesIO(partial[:-1]), io.BytesIO(), meta, groups)


def test_first_slot_overlap_is_full_vocabulary_overlap_with_permuted_support():
    p = np.array([[0.5, 0.2, 0.3]])
    q = np.array([[0.4, 0.6]])
    assert overlap(np.array([[3, 8, 4]]), p, np.array([[4, 3]]), q).item() == pytest.approx(0.8)
    with pytest.raises(ValueError, match="Duplicate"):
        overlap(np.array([[3, 8, 4]]), p, np.array([[3, 3]]), q)


def test_one_slot_cost_screen_excludes_wider_cycles_and_other_batches():
    rows = [{"batch": 3, "width": 2, "sample": "x", "total_ms": 100, "draft_ms": 20},
            {"batch": 3, "width": 3}, {"batch": 1, "width": 2}]
    screen = cycle_screen(rows, 3, 0.75, 0.4, 0)["x"]
    assert screen["relative_rate"] == pytest.approx(1)
    assert screen["break_even_if_free"] == pytest.approx(0.4)
    assert cycle_screen(rows, 3, 0.75, 0.4, 10)["x"]["break_even_overlap"] == pytest.approx(0.575)
    with pytest.raises(ValueError, match="No one-proposal"):
        cycle_screen(rows, 2, 0.75, 0.4, 10)


def test_copy_bound_excludes_future_tokens_and_resets_between_requests():
    ids = np.array([[5, 6, 7]] * 4)
    p = np.array([[0.3, 0.5, 0.2]] * 4)
    q = np.array([[0.1, 0.1, 0.8]] * 4)
    anchors = np.array([5, 6, 7, 7])
    upper = copy_bound(ids, p, ids, q, anchors, [3, 1], window=2)
    np.testing.assert_allclose(upper, [0.6, 1.0, 0.8, 0.4])


def test_ridge_matches_augmented_least_squares_and_never_reads_label_as_input():
    rng = np.random.default_rng(17)
    record = {k: bits(rng.normal(size=(24, 5))) for k in ["prev", "mid", "embed", "label"]}
    x = features(record)
    y = unpack(record["label"])
    assert np.array_equal(x, features({**record, "label": bits(np.zeros_like(y))}))
    meta = {"split": "train"}
    _, w, n = fit([(meta, {k: v[:12] for k, v in record.items()}),
                   (meta, {k: v[12:] for k, v in record.items()})], 0.25)
    assert n == len(x)
    expected = np.linalg.lstsq(np.vstack([x, np.eye(15) * np.sqrt(n * 0.25)]),
                               np.vstack([y, np.zeros((15, 5))]), rcond=None)[0]
    np.testing.assert_allclose(w, expected, rtol=1e-4, atol=1e-6)
    with pytest.raises(ValueError, match="Training"):
        fit([({"split": "validation"}, record)], 0.25)


def test_mlx_readout_matches_cpu_feature_order_and_target_softcap():
    mx = pytest.importorskip("mlx.core")
    from myron.tether.glimmer_mlx import head, predict

    rng = np.random.default_rng(29)
    data = {k: bits(rng.normal(size=(3, 8))) for k in ("prev", "mid", "embed")}
    weight = rng.normal(size=(24, 8)).astype(np.float32)
    table = mx.array(unpack(data["embed"]))
    body = SimpleNamespace(embed_tokens=lambda idx: table[idx], embed_norm=lambda x: x)
    lm = SimpleNamespace(model=body, output_multiplier=0.25, final_logit_softcapping=3, lm_head=lambda x: x)
    with mx.stream(mx.cpu):
        out = predict(lm, mx.array(weight), mx.array(unpack(data["prev"])), mx.array(unpack(data["mid"])), mx.arange(3))
    ref = features(data) @ weight
    np.testing.assert_allclose(np.asarray(out), ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(head(lm, out)), 3 * np.tanh(ref / 12), rtol=1e-5, atol=1e-5)


def test_shortlist_preserves_missing_probability_and_has_dense_loss_gradient():
    torch = pytest.importorskip("torch")
    from myron.tether.flash_distill import first_proposal_loss
    from myron.tether.glimmer_distill import shortlist

    ids = torch.tensor([[1, 2, 5], [1, 4, 5]])
    p = torch.tensor([[0.3, 0.2, 0.5], [0.4, 0.1, 0.5]])
    vocab, target = shortlist(ids, p, 2)
    assert vocab.tolist() == [1, 5]
    torch.testing.assert_close(target[:, 0], torch.tensor([[0.3, 0.5], [0.4, 0.5]]))
    logits = torch.tensor([[[0.4, 1.2]], [[-0.2, 0.7]]], requires_grad=True)
    actual = first_proposal_loss(logits, target, torch.tensor([True, False]))
    q = logits[:, 0].softmax(-1)
    expected = -0.25 * (target[:, 0] * q.log()).sum(-1) - torch.minimum(target[:, 0], q).sum(-1)
    ref = (2 * expected[0] + expected[1]) / 3
    torch.testing.assert_close(torch.autograd.grad(actual, logits)[0], torch.autograd.grad(ref, logits)[0])
    with pytest.raises(ValueError, match="probabilities"):
        shortlist(ids, p * 2, 2)


def test_slot_export_matches_pytorch_and_rejects_corrupt_reference():
    torch = pytest.importorskip("torch")
    pytest.importorskip("mlx.core")
    from myron.tether.flash import FlashTether
    from myron.tether.glimmer_mlx import load_slot

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        model = FlashTether(torch.arange(64), hidden=16, width=8, slots=1)
        probe = torch.randn(2, 3, 16)
        bundle = {k: v.numpy() for k, v in model.state_dict().items()}
        bundle.update(probe=probe.numpy(), ref=model(*probe)[:, 0].detach().numpy())
        _, vocab, err, bf16_err = load_slot(bundle)
        assert err < 1e-5 and bf16_err < 0.05 and vocab.tolist() == list(range(64))
        with pytest.raises(ValueError, match="disagree"):
            load_slot({**bundle, "ref": bundle["ref"] + 1})
