import torch

from myron.tether.flash import FlashTether, anchors, loss, prefix_yield


def test_flash_replay_matches_single_turn_boundaries():
    from myron.tether.flash_train import chat_replay, split_sizes

    messages = [{"role": "user", "content": "  Q?"}, {"role": "assistant", "content": "a" * 50,
                                                     "reasoning_content": "r" * 130}]

    def encode(text):
        return [ord(c) + 1000 for c in text]

    for reasoning, mode, marker in ((True, "high", [34]), (False, "low", [])):
        ids, mask, truncated = chat_replay(messages, encode, 128, reasoning=reasoning)
        prefix = [1, 36, *encode('{"reasoning_effort": "' + mode + '"}'), 37, 3, *encode("  Q?"), 4]
        answer = marker + encode("r" * 130 if reasoning else "a" * 50)
        assert ids[:len(prefix)] == prefix
        assert [i for i, keep in zip(ids, mask) if keep] == answer[:128 - len(prefix)]
        assert truncated is reasoning and len(ids) == len(mask) == 128
        assert all(i == 0 for i in ids[len(prefix) + len(answer):])
    messages[0]["content"] = "a" * 43
    assert chat_replay(messages, encode, 128, reasoning=True) is None
    assert split_sizes(128) == (48, 48, 416)


def test_pending_token_is_not_in_the_readout():
    tokens = torch.tensor([[2, 7, 4, 9, 3, 0]])
    mask = torch.tensor([[False, True, True, True, True, False]])
    rows, prev, targets, seen = anchors(tokens, tokens + 10, mask, 2)
    assert rows.tolist() == [0, 0] and prev.tolist() == [0, 1]
    assert targets.tolist() == [[17, 14], [14, 19]]
    assert seen.tolist() == [[4, 9], [9, 3]]
    assert prefix_yield(targets, targets, seen).tolist() == [2, 2]


def test_prefix_and_unreachable_slot_gradients():
    labels = torch.tensor([[0, 1, 2], [1, 2, 0]])
    seen = torch.tensor([[0, 3, 2], [1, 2, 0]])
    logits = torch.zeros(2, 3, 3, requires_grad=True)
    loss(logits, labels, seen, torch.arange(3)).backward()
    assert not logits.grad[0, 2].count_nonzero()
    assert logits.grad[1, 2].count_nonzero()
    assert prefix_yield(labels, labels, seen).tolist() == [3, 4]


def test_tether_updates_and_reloads():
    torch.manual_seed(1)
    model = FlashTether(torch.arange(32), hidden=16, width=32, slots=3)
    x, e = torch.randn(2, 12, 16)
    before = model(x, e)
    before.square().mean().backward()
    assert all(p.grad.isfinite().all() and p.grad.abs().max() for p in model.parameters())
    torch.optim.SGD(model.parameters(), .1).step()
    copy = FlashTether(torch.arange(32), hidden=16, width=32, slots=3)
    copy.load_state_dict(model.state_dict())
    assert not torch.equal(before, model(x, e))
    torch.testing.assert_close(model(x, e), copy(x, e), rtol=0, atol=0)


def test_grouped_shortcut_keeps_token_slots_and_reads_each_active_expert_once():
    from myron.quant.flash import compact
    from myron.quant.flash_eval import routed
    from myron.tether.flash_train import grouped_shortcut

    gen = torch.Generator().manual_seed(51)
    def rand(*dims):
        return torch.randn(*dims, generator=gen)

    streams = rand(5, 3, 3, 64)
    fields = {
        "shortcut_moe_reader.read_logit": rand(3),
        "shortcut_moe_pre_norm.weight": rand(64),
        "gate.weight": rand(12, 64),
        "router_biases": torch.tensor([-1e6] + [0.] * 11),
        "routed_expert_down_proj.weight": rand(32, 64),
        "routed_expert_up_proj.weight": rand(64, 32),
        "routed_expert_norm.weight": rand(32),
    }
    banks = []
    for i in range(12):
        up = torch.randint(0, 256, (64, 16), generator=gen, dtype=torch.uint8)
        down = torch.randint(0, 256, (32, 32), generator=gen, dtype=torch.uint8)
        bank = up, torch.full((64, 1), 121, dtype=torch.uint8), down, torch.full((32, 2), 121, dtype=torch.uint8)
        banks.append(compact(bank, torch.arange(0, 64, 2)) if i % 2 else bank)
    seen = []

    def load(i):
        seen.append(i)
        return banks[i]

    expected = [routed(chunk, fields.__getitem__, banks.__getitem__) for chunk in streams.split(2)]
    actual, ids = grouped_shortcut(streams, fields.__getitem__, load, sequences=2, max_rows=4)
    assert seen == ids.unique().tolist() and 0 not in seen
    assert torch.equal(ids, torch.cat([x[1] for x in expected]))
    torch.testing.assert_close(actual, torch.cat([x[0] for x in expected]), atol=2e-5, rtol=1e-5)


def test_flare_draft_variant_keeps_control(tmp_path):
    import json
    from safetensors.torch import save_file
    from myron.quant.artifacts import sha
    from myron.quant.flash_flare import fork_with_draft
    base, draft, out = [tmp_path / key for key in ("base", "draft", "tether")]
    base.mkdir()
    draft.mkdir()
    for name in ("config.json", "tekken.json", "LICENSE.md"):
        (base / name).write_text("{}")
    (base / "params.json").write_text(json.dumps({"myron_tp2": {"manifest": "identity"}}))
    save_file({"target": torch.ones(4)}, base / "target.safetensors")
    index = "consolidated.safetensors.index.json"
    (base / index).write_text(json.dumps({"metadata": {"total_size": 16},
                                         "weight_map": {"target": "target.safetensors"}}))
    save_file({"slot": torch.arange(12, dtype=torch.bfloat16)}, draft / "draft.safetensors")
    digest = sha(draft / "draft.safetensors")
    (draft / "draft.json").write_text(json.dumps({"source": "identity", "sha256": digest}))
    (draft / "verify.json").write_text(json.dumps({"passed": True, "sha256": digest}))
    fork_with_draft(base, out, draft)
    assert (out / "target.safetensors").samefile(base / "target.safetensors")
    assert json.loads((base / index).read_text())["metadata"]["total_size"] == 16
    assert json.loads((out / index).read_text())["metadata"]["total_size"] == 40
