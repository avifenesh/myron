"""Training-specific input, split and checkpoint checks independent of CUDA."""

import json

import pytest

torch = pytest.importorskip("torch")
from myron.recipes.qwen_style.data import batch, check_splits, read_rows  # noqa: E402


class Raw:
    @staticmethod
    def encode(text, *, add_special_tokens):
        from types import SimpleNamespace
        assert not add_special_tokens
        return SimpleNamespace(ids=[ord(c) for c in text])


def test_lexical_features_and_explicit_padding(tmp_path):
    f = tmp_path / "data.jsonl"
    f.write_text('{"text":" A! Lost suffix","label":17}\n{"text":"a","label":0}\n')
    rows = read_rows(f, Raw(), 3)
    assert rows == [([32, 65, 33], 17), ([97], 0)]
    output = batch(rows + [([248044, 10], 1)], device="cpu")
    assert output["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0], [1, 1, 0]]
    assert output["labels"].tolist() == [17, 0, 1]


@pytest.mark.parametrize("text,label", [("  ", 1), ("Ada", True), ("Ada", -1), ("Ada", 18), ("Ada", "1")])
def test_no_bad_labels(tmp_path, text, label):
    f = tmp_path / "rows.jsonl"
    f.write_text(json.dumps(dict(text=text, label=label)))
    with pytest.raises(ValueError):
        read_rows(f, Raw(), 512)


def test_adapter_rejects_unrelated_base_and_corruption(tmp_path):
    pytest.importorskip("triton")
    pytest.importorskip("safetensors")
    pytest.importorskip("myron.quant.affine")
    from myron.recipes.qwen_style.adapter import metadata
    from myron.quant.affine.qwen import SOURCES, sha256
    hashes = {}
    for name in ("classifier.safetensors", "adapter_config.json", "adapter_model.safetensors"):
        (tmp_path / name).write_bytes(b"immutable")
        hashes[name] = sha256(tmp_path / name)
    meta = dict(model="q38", revision=SOURCES["q38"].revision, format="drinkme-style-v1",
                pooling="masked_mean", files=hashes, profile="a100", label_names=["one", "two"])
    (tmp_path / "style.json").write_text(json.dumps(meta))
    assert metadata(tmp_path, "q38", "a100") == meta
    for name, profile in [("q38", "l4"), ("q4", "a100")]:
        with pytest.raises(ValueError, match="Different"):
            metadata(tmp_path, name, profile)
    (tmp_path / "classifier.safetensors").write_bytes(b"another head")
    with pytest.raises(ValueError, match="Corrupt"):
        metadata(tmp_path, "q38", "a100")


def test_denies_protected_inputs_and_leaking_documents(tmp_path):
    train = tmp_path / "train.jsonl"
    valid = tmp_path / "val.jsonl"
    train.write_text('{"text":"My first letter.","label":1,"group_id":"book A"}\n')
    valid.write_text('{"text":"Another fragment.","label":1,"group_id":"book A"}\n')
    with pytest.raises(ValueError, match="LeakageGuard"):
        check_splits(train, valid)
    valid.write_text('{"text":"Another author.","label":2,"group_id":"book B"}\n')
    check_splits(train, valid)
    (tmp_path / "NEVER-TRAIN.txt").touch()
    with pytest.raises(PermissionError):
        check_splits(train, None)


def test_short_accumulation_group_matches_one_full_batch():
    from myron.backends.torch_cuda.runner import TorchTrainState
    from myron.recipes.qwen_style.train import StyleRecipe

    class Readout(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head = torch.nn.Linear(1, 3)

        def forward(self, input_ids, attention_mask, labels):
            inputs = (input_ids * attention_mask).sum(1, keepdim=True).float()
            return {"loss": torch.nn.functional.cross_entropy(self.head(inputs), labels)}

    torch.manual_seed(48)
    model = Readout()
    rows = [([1, 2], 0), ([2], 1), ([3, 4], 2), ([5], 2), ([1, 3], 1)]
    full = model(**batch(rows, device="cpu"))["loss"]
    expected = torch.autograd.grad(full, tuple(model.parameters()))
    recipe = StyleRecipe(model, rows, [], micro=2, accumulate=4, epochs=1, head_lr=5.e-4)
    loss, info = recipe.forward_and_loss(TorchTrainState(model), rows)
    loss.backward()
    torch.testing.assert_close(loss, full)
    assert info == {"examples": 5, "tokens": 8}
    for p, grad in zip(model.parameters(), expected, strict=True):
        torch.testing.assert_close(p.grad, grad)


def test_classifier_pack_binding_and_full_reload(tmp_path):
    pytest.importorskip("triton")
    pytest.importorskip("myron.quant.affine")
    pytest.importorskip("peft")
    from types import SimpleNamespace
    from transformers import PretrainedConfig
    from myron.backends.torch_cuda.runner import TorchTrainState, _export_cpu_state_dict
    from myron.recipes.qwen_style import adapter
    from myron.recipes.qwen_style.model import Classifier
    from myron.recipes.qwen_style.train import StyleRecipe

    class Trunk(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = PretrainedConfig(hidden_size=4)
            self.layers = torch.nn.ModuleList([torch.nn.ModuleDict({"q_proj": torch.nn.Linear(4, 4)})])
            self.drinkme_manifest_sha256 = "a" * 64

        def forward(self, input_ids, **kwargs):
            x = torch.nn.functional.one_hot(input_ids % 4, 4).float()
            return SimpleNamespace(last_hidden_state=self.layers[0]["q_proj"](x))

    torch.manual_seed(48)
    model = Classifier(Trunk(), labels=3, rank=2, checkpoint=False)
    rows = [([1, 2], 0), ([3], 1)]
    recipe = StyleRecipe(model, rows, [], micro=1, accumulate=2, epochs=1, head_lr=5.e-4)
    assert recipe.parity_gate(TorchTrainState(model)).passed
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.normal_()
    assert not recipe.parity_gate(TorchTrainState(model)).passed
    expected = model(**batch(rows, device="cpu"))["logits"].detach()
    state, partial = _export_cpu_state_dict(model, True)
    assert partial and len(state) == 4 and set(state) == {k for k, p in model.named_parameters() if p.requires_grad}
    labels = ["alpha", "beta", "gamma"]
    path = tmp_path / "adapter"
    adapter.save(model, path, name="q38", profile="a100", label_names=labels)
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.zero_()
    model.manifest_sha256 = "b" * 64
    with pytest.raises(ValueError, match="frozen checkpoint"):
        adapter.restore(model, path, name="q38", profile="a100")
    model.manifest_sha256 = "a" * 64
    assert adapter.restore(model, path, name="q38", profile="a100") == labels
    assert torch.equal(expected, model(**batch(rows, device="cpu"))["logits"])


def test_update_audit_detects_frozen_drift_and_checks_optimizer_groups(tmp_path):
    pytest.importorskip("triton")
    pytest.importorskip("myron.quant.affine")
    pytest.importorskip("peft")
    from types import SimpleNamespace
    from transformers import PretrainedConfig
    from myron.quant.affine.qwen import HostWords
    from myron.backends.torch_cuda.runner import CudaEngineRunner
    from myron.protocol import RunConfig
    from myron.recipes.qwen_style.model import Classifier
    from myron.recipes.qwen_style.train import StyleRecipe, evaluate
    from myron.recipes.qwen_style.verify import UpdateAudit

    class Trunk(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = PretrainedConfig(hidden_size=4)
            self.embed_tokens = HostWords(torch.eye(4))
            self.layers = torch.nn.ModuleList([torch.nn.ModuleDict({"q_proj": torch.nn.Linear(4, 4)})])

        def forward(self, input_ids, **kwargs):
            hidden = self.layers[0]["q_proj"](self.embed_tokens(input_ids))
            return SimpleNamespace(last_hidden_state=hidden)

    torch.manual_seed(101)
    model = Classifier(Trunk(), labels=3, rank=2, checkpoint=False)
    rows = [([1, 2], 0), ([3], 1), ([1], 2)]
    val = [([2], 0), ([3, 2], 1)]
    audit = UpdateAudit(model, rows, 1.e-3, 2.e-3)
    cfg = RunConfig(run_dir=tmp_path, total_steps=2, lr=1.e-3, min_lr_ratio=1., warmup_steps=0,
                    eval_every=2, ckpt_every=0, save_trainable_only=True, primary_metric="macro_f1")
    recipe = StyleRecipe(model, rows, val, micro=1, accumulate=2, epochs=1, head_lr=2.e-3, audit=audit)
    result = CudaEngineRunner(cfg).run(recipe)
    checks = audit.finish(model, result.completed_steps)
    assert checks["step_two_gradient_norms"]["count"] == 4
    assert checks["adapter_max_logit_delta"] > 0
    assert recipe.last_validation == evaluate(model.eval(), val, 1)
    assert not model.training
    base = model.backbone.get_base_model()
    base.embed_tokens.weight[0, 0] = 0
    with pytest.raises(ValueError, match="Host table"):
        audit.finish(model, 2)
    base.embed_tokens.weight[0, 0] = 1
    with torch.no_grad():
        base.layers[0]["q_proj"].base_layer.weight.add_(.1)
    with pytest.raises(ValueError, match="Frozen parameters"):
        audit.finish(model, 2)
