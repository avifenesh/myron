"""Signature recipe: what each loss term sees, which rows and depths are read, and what an evaluation may report."""
import math
import warnings
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from myron.adapters import extract_trainable_state_dict  # noqa: E402
from myron.contracts import ValDeltaGate  # noqa: E402
from myron.contracts.val_delta import check_slices_measured  # noqa: E402
from myron.protocol import SliceMetric, SliceScores  # noqa: E402
from myron.recipes.orthogonal_signature import (  # noqa: E402
    MultiDepthSpanReadout,
    OrthogonalSignatureClassifier,
    OrthogonalSignatureRecipe,
    SignatureBatch,
    compute_orthogonal_signature_loss,
)
from myron.recipes.signature_varlen import selective_trunk_states  # noqa: E402
from myron.weight_ops.ema_swa import uniform_swa_soup  # noqa: E402
from myron.weight_ops.wise_ft import layerwise_wise_ft  # noqa: E402


class Backbone(torch.nn.Module):
    def __init__(self, hidden=24, layers=3):
        super().__init__()
        self.emb = torch.nn.Embedding(100, hidden)
        self.layers = torch.nn.ModuleList(torch.nn.Linear(hidden, hidden) for _ in range(layers))

    def forward(self, input_ids, attention_mask, **_):
        x = self.emb(input_ids) * attention_mask.unsqueeze(-1).float()
        states = [x]
        for layer in self.layers:
            x = x + torch.tanh(layer(x))
            states.append(x)
        return type("Out", (), {"hidden_states": tuple(states)})()


def classifier(seed=0, **head):
    torch.manual_seed(seed)
    options = {"sub_centers": 4, "sig_dim": 24, "prompt_dim": 16, "dropout": 0.0, "n_target_classes": 18} | head
    return OrthogonalSignatureClassifier(Backbone(), 24, (1, 3), **options)


def batch(rows=36, classes=6, seed=0, **fields):
    gen = torch.Generator().manual_seed(seed)
    labels = torch.arange(rows) % classes
    return SignatureBatch(
        input_ids=torch.randint(1, 90, (rows, 16), generator=gen), attention_mask=torch.ones(rows, 16, dtype=torch.long),
        labels=labels, family_ids=labels // 2, prompt_group_ids=torch.arange(rows) // classes, **fields)


def loss_and_grads(model, data, **options):
    model.zero_grad()
    loss, metrics = compute_orthogonal_signature_loss(model, data, **options)
    loss.backward()
    return loss.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}, metrics


# --- route labels -------------------------------------------------------------------------------------------------


def test_route_labels_alone_do_not_change_the_default_loss():
    model, plain = classifier(), batch()
    routed = replace(plain, route_ids=torch.arange(36) % 5)
    base, base_grads, _ = loss_and_grads(model, plain)
    same, same_grads, _ = loss_and_grads(model, routed)
    assert torch.equal(base, same)
    assert all(torch.equal(base_grads[n], same_grads[n]) for n in base_grads)


def test_the_route_boost_doubles_pairs_from_two_known_routes():
    model, plain = classifier(), batch(rows=8, classes=2)
    routes = torch.tensor([0, 0, 1, 1, -1, 0, 1, 0])
    _, _, metrics = loss_and_grads(model, replace(plain, route_ids=routes), route_pos_boost=2.0)
    with torch.no_grad():
        _, u, _ = model(plain.input_ids, plain.attention_mask)
    sims, labels, eye = (u @ u.t()) / 0.08, plain.labels, torch.eye(8, dtype=torch.bool)
    rivals = (plain.family_ids[None] == plain.family_ids[:, None]) & (labels[None] != labels[:, None])
    log_prob = sims - torch.where(rivals, sims * 1.35, sims).masked_fill(eye, -1e9).logsumexp(1, keepdim=True)
    rows = []
    for i in range(8):
        weights = {j: 2.0 if min(routes[i], routes[j]) >= 0 and routes[i] != routes[j] else 1.0
                   for j in range(8) if j != i and labels[i] == labels[j]}
        rows.append(-sum(w * log_prob[i, j] for j, w in weights.items()) / sum(weights.values()))
    assert metrics["supcon_loss"] == pytest.approx(float(torch.stack(rows).mean()), abs=1e-5)


# --- sub-centres --------------------------------------------------------------------------------------------------


def crafted(model, favourite, monkeypatch, classes=18, rows=36):
    """Give every row the similarities of a chosen sub-centre: favourite(row, class)."""
    data = batch(rows=rows, classes=classes)
    original = type(model).forward_subcenters

    def forward(self, *args, **kwargs):
        cos, sims, u_sig, u_prompt = original(self, *args, **kwargs)
        chosen = torch.tensor([favourite(i, int(c)) for i, c in enumerate(data.labels)])
        sims = torch.zeros_like(sims) + sims * 0.0
        sims[torch.arange(rows), data.labels, chosen] = 1.0
        return cos, sims, u_sig, u_prompt

    monkeypatch.setattr(type(model), "forward_subcenters", forward)
    return data


@pytest.mark.parametrize("weight", [0.0, 1.0])
def test_a_class_on_one_subcentre_is_seen_when_the_favourites_differ_between_classes(monkeypatch, weight):
    model = classifier(subcenter_temp=0.12)
    data = crafted(model, lambda row, label: label % 4, monkeypatch)
    _, metrics = compute_orthogonal_signature_loss(model, data, subcenter_diversity_weight=weight)
    assert metrics["sub_max_share"] > 0.95


def test_the_balance_term_punishes_collapse_and_not_a_class_that_uses_what_its_rows_allow(monkeypatch):
    def balance(favourite):
        with monkeypatch.context() as patch:
            model = classifier(subcenter_temp=0.12)
            data = crafted(model, favourite, patch)
            on, _ = compute_orthogonal_signature_loss(model, data, subcenter_diversity_weight=1.0)
            off, _ = compute_orthogonal_signature_loss(model, data)
            repel = torch.nn.functional.normalize(model.head.prototypes, dim=-1)
            gram = torch.einsum("cmd,cnd->cmn", repel, repel)[:, ~torch.eye(4, dtype=torch.bool)]
            return (on - off - torch.relu(gram - 0.35).pow(2).mean()).item() / 0.6

    # Two rows per class: on one sub-centre the class wastes log 2, on two it uses all it can.
    assert balance(lambda row, label: label % 4) == pytest.approx(math.log(2), abs=0.01)
    assert balance(lambda row, label: (label + row // 18) % 4) == pytest.approx(0.0, abs=1e-6)


def test_the_logged_share_is_counted_also_when_the_term_is_off():
    model, data = classifier(sub_centers=3), batch(rows=30, classes=5)
    _, metrics = compute_orthogonal_signature_loss(model, data)
    with torch.no_grad():
        _, sims, _, _ = model.forward_subcenters(data.input_ids, data.attention_mask)
    best = sims[torch.arange(30), data.labels].argmax(-1)
    shares = [best[data.labels == c].bincount().max().item() / 6 for c in range(5)]
    assert metrics["sub_max_share"] == pytest.approx(sum(shares) / 5, abs=1e-6)


def test_training_with_the_term_spreads_classes_that_sat_on_one_subcentre():
    model, data = classifier(subcenter_temp=0.12), batch(rows=48, classes=6)

    def share():
        with torch.no_grad():
            _, sims, u, _ = model.forward_subcenters(data.input_ids, data.attention_mask)
        use = torch.softmax(sims[torch.arange(48), data.labels] / 0.12, dim=-1)
        return torch.stack([use[data.labels == c].mean(0).max() for c in range(6)]).mean().item(), u

    _, u = share()
    with torch.no_grad():  # class c sits on sub-centre c % 4: no index is used more than the others
        for c in range(6):
            model.head.prototypes[c] = torch.nn.functional.normalize(torch.randn(4, 24), dim=-1)
            model.head.prototypes[c, c % 4] = torch.nn.functional.normalize(u[data.labels == c].mean(0), dim=0)
    assert share()[0] > 0.85
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(200):
        loss, _ = compute_orthogonal_signature_loss(model, data, subcenter_diversity_weight=0.2)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert share()[0] < 0.45  # even is 0.25


# --- weights that need a part of the head -------------------------------------------------------------------------


def test_a_weight_without_its_part_of_the_head_is_an_error_before_the_first_step():
    model, data = classifier(), batch(route_ids=torch.arange(36) % 5)
    for option, part in (("subcenter_diversity_weight", "subcenter_temp"), ("route_adv_weight", "n_routes"),
                         ("prompt_purity_weight", "prompt_purity_weight")):
        with pytest.raises(ValueError, match=part):
            compute_orthogonal_signature_loss(model, data, **{option: 0.1})
        recipe = OrthogonalSignatureRecipe(lambda _cfg: type("S", (), {"model": model})(), None, **{option: 0.1})
        with pytest.raises(ValueError, match=part):
            recipe.build_state(None)


def test_heads_with_nothing_to_spread_still_train():
    one = classifier(sub_centers=1, n_routes=1)
    loss, _ = compute_orthogonal_signature_loss(
        one, batch(route_ids=torch.zeros(36, dtype=torch.long)), subcenter_diversity_weight=0.1, route_adv_weight=0.1)
    assert torch.isfinite(loss)
    full = classifier(subcenter_temp=0.12, n_routes=5, prompt_purity_weight=0.1)
    options = {"subcenter_diversity_weight": 0.18, "route_adv_weight": 0.08, "prompt_purity_weight": 0.1}
    loss, _ = compute_orthogonal_signature_loss(full, batch(route_ids=torch.arange(36) % 5), **options)
    assert torch.isfinite(loss)
    OrthogonalSignatureRecipe(lambda _cfg: type("S", (), {"model": full})(), None, **options).build_state(None)


# --- orthogonality ------------------------------------------------------------------------------------------------


def overlap(model):
    sig_rows = torch.linalg.qr(model.head.sig_proj.weight.t()).Q
    prompt = torch.nn.functional.normalize(model.head.prompt_proj.weight, dim=-1)
    return float((prompt @ sig_rows).pow(2).sum(-1).mean().detach())


def test_the_projection_weight_pulls_a_copied_prompt_projection_away_and_the_default_does_not():
    ends = {}
    for weight in (0.0, 1.0):
        model = classifier(sub_centers=2)
        with torch.no_grad():
            model.head.prompt_proj.weight.copy_(model.head.sig_proj.weight[:16])
        assert overlap(model) == pytest.approx(1.0, abs=1e-4)
        optimizer = torch.optim.AdamW(model.head.parameters(), lr=3e-3)
        for step in range(150):
            loss, metrics = compute_orthogonal_signature_loss(model, batch(seed=step % 5), ortho_proj_weight=weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        ends[weight] = overlap(model)
    assert ends[1.0] < 0.05 < 0.3 < ends[0.0]
    assert metrics["ortho_overlap"] < 0.05


# --- readout ------------------------------------------------------------------------------------------------------


def test_the_first_token_of_every_row_is_dropped_on_either_padding_side():
    torch.manual_seed(0)
    readout = MultiDepthSpanReadout(8, (0, 1), dropout=0.0, include_cadence_std=True, include_discourse_pool=True)
    texts = [torch.randn(2, n, 8) for n in (5, 9, 3)]  # two depths each

    def pool(rows, side, width):
        states, mask = torch.zeros(2, len(rows), width, 8), torch.zeros(len(rows), width, dtype=torch.long)
        for i, text in enumerate(rows):
            n = text.shape[1]
            at = slice(width - n, width) if side == "left" else slice(0, n)
            states[:, i, at], mask[i, at] = text, 1
        return readout.pool(tuple(states), mask)

    alone = torch.cat([pool([t], "right", t.shape[1]) for t in texts[:2]])
    for side in ("right", "left"):
        torch.testing.assert_close(pool(texts, side, 9)[:2], alone, atol=1e-5, rtol=0)
    # The first token really is left out.
    changed = texts[0].clone()
    changed[:, 0] += 5.0
    torch.testing.assert_close(pool([changed, texts[1]], "left", 9)[0], alone[0], atol=1e-5, rtol=0)


@pytest.mark.parametrize("strict", [True, False])
def test_weights_from_before_the_change_leave_out_the_token_that_they_were_trained_without(strict):
    """Also in a run that was interrupted before it. The state of such a run does not name the rule."""
    data = batch(rows=4)
    mask = (torch.arange(16)[None] >= torch.tensor([0, 3, 6, 9])[:, None]).long()  # three rows are padded on the left
    data.input_ids[:, 9] = torch.tensor([5, 6, 7, 8])
    model, saved = classifier(), classifier(seed=1).state_dict()
    model.load_state_dict(saved)
    new = model(data.input_ids, mask)[0]
    del saved["readout.first_token_of_row"]
    model.load_state_dict(saved, strict=strict)
    old = model(data.input_ids, mask)[0]
    assert torch.equal(old[0], new[0]) and not torch.isclose(old[1:], new[1:]).all(1).any()
    model.readout.drop_first_token = False
    torch.testing.assert_close(model(data.input_ids, mask)[0][1:], old[1:])
    model.readout.drop_first_token = True
    again = classifier()
    again.load_state_dict(model.state_dict())
    assert torch.equal(again(data.input_ids, mask)[0], old)
    # Weights of the trunk alone say nothing about a head.
    fresh = classifier()
    fresh.load_state_dict({k: v for k, v in saved.items() if k.startswith("backbone.")}, strict=False)
    assert fresh.readout.first_token_of_row


def left_padded():
    data = batch(rows=4)
    return data.input_ids, (torch.arange(16)[None] >= torch.tensor([0, 3, 6, 9])[:, None]).long()


@pytest.mark.parametrize("rule", ["of today", "from before the change"])
def test_a_snapshot_of_the_trained_weights_keeps_the_rule_of_its_head(rule):
    """Without it, the weights were taken for those of a run from before the change."""
    model, fresh = classifier(), classifier()
    model.readout.first_token_of_row.fill_(rule == "of today")
    with torch.no_grad():
        model.head.sig_proj.weight.mul_(1.5)
    snapshot = extract_trainable_state_dict(model)
    assert snapshot.keys() == model.state_dict().keys()
    fresh.load_state_dict(snapshot, strict=False)
    assert torch.equal(fresh(*left_padded())[0], model(*left_padded())[0])


def test_states_from_before_and_after_the_change_can_be_averaged():
    """As at the end of a chain of stages that went on with a newer version."""
    old = classifier(seed=1).state_dict()
    del old["readout.first_token_of_row"]
    next_stage = classifier()
    next_stage.load_state_dict(old)
    new, base = next_stage.state_dict(), classifier(seed=2).state_dict()
    for states in ([old, new], [new, old], [old, old]):
        soup = uniform_swa_soup(states)
        assert all(torch.equal(soup[k], old[k]) for k in old)
        assert not soup.get("readout.first_token_of_row", False)
    two_rules = "two rules for rows that are padded on the left, and their average has that of the "  # base has that of today
    for tuned in (old, new):  # the older rule is that of the weights which are mixed into the base
        with pytest.warns(UserWarning, match=two_rules + "soup") as warned:
            mixed = layerwise_wise_ft(base, tuned, {"all": 1.0}, lambda key: "all")
        assert warned[0].filename == __file__
        model = classifier()
        model.load_state_dict(mixed)
        assert torch.equal(model(*left_padded())[0], next_stage(*left_padded())[0])
    with pytest.warns(UserWarning, match=two_rules + "first one") as warned:
        uniform_swa_soup([old, base])
    assert warned[0].filename == __file__
    del new["head.sig_proj.weight"]
    with pytest.raises(ValueError, match="keys do not match"):
        uniform_swa_soup([old, new])


@pytest.mark.parametrize("name, options", [
    ("DebertaV2", {"conv_kernel_size": 3, "conv_act": "gelu", "relative_attention": True, "position_biased_input": False,
                   "pos_att_type": ["p2k", "c2p"], "max_relative_positions": 16, "norm_rel_ebd": "layer_norm",
                   "share_att_key": True}),
    ("DebertaV2", {}),
    ("Electra", {"embedding_size": 16}),
    ("Bert", {}),
    ("Qwen3", {"num_key_value_heads": 2, "head_dim": 8}),
    ("Gemma", {"num_key_value_heads": 2, "head_dim": 8}),
])
@pytest.mark.parametrize("checkpointing", [False, True])
def test_selected_depths_equal_the_full_hidden_states(name, options, checkpointing):
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    config = getattr(transformers, f"{name}Config")(
        vocab_size=100, hidden_size=32, num_hidden_layers=4, num_attention_heads=4, intermediate_size=64,
        max_position_embeddings=64, hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0, pad_token_id=0, **options)
    trunk = getattr(transformers, f"{name}Model")(config).train(checkpointing)
    if checkpointing:
        trunk.gradient_checkpointing_enable()
    ids, mask = torch.randint(1, 100, (3, 12)), torch.ones(3, 12, dtype=torch.long)
    mask[0, 8:] = 0
    full = trunk(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
    some = selective_trunk_states(trunk, ids, mask, (0, 1, 2, 4))
    for depth in (0, 1, 2, 4):
        torch.testing.assert_close(some[depth], full[depth], atol=0, rtol=0)

    def grads(states):
        trunk.zero_grad()
        sum(states[d].float().pow(2).mean() for d in (0, 1, 2, 4)).backward()
        return [p.grad.clone() for p in trunk.parameters() if p.grad is not None]

    for got, expected in zip(grads(some), grads(full), strict=True):
        torch.testing.assert_close(got, expected)


# --- evaluation ---------------------------------------------------------------------------------------------------


def recipe_and_state(model, **options):
    state = type("State", (), {"model": model})()
    return OrthogonalSignatureRecipe(lambda _cfg: state, None, **options), state


def test_a_score_that_is_nan_from_the_start_is_reported():
    fine, broken = SliceMetric(0.5, 36), SliceMetric(float("nan"), 36)
    with pytest.warns(UserWarning, match="score of dev is NaN at step 0, so the validation gate holds every checkpoint$"):
        check_slices_measured({"dev": broken, "other": fine}, 0)
    with pytest.raises(ValueError, match="nothing to score in none,"):
        check_slices_measured({"dev": broken, "other": fine, "none": SliceMetric(float("nan"), 0)}, 0)
    with pytest.warns(UserWarning, match="score of dev was NaN at step 0, so the validation gate holds every checkpoint of"):
        check_slices_measured({"dev": fine, "other": fine}, 4, SliceScores(0, 0.5, {"dev": broken, "other": fine}))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_slices_measured({"dev": fine, "new": fine}, 4, SliceScores(0, 0.5, {"dev": fine, "gone": broken}))


def test_a_model_that_diverged_does_not_score_like_a_guess():
    model = classifier()
    recipe, state = recipe_and_state(model)
    fine = recipe.evaluate_slice(state, "dev", [batch(classes=18)])
    assert math.isfinite(fine.score) and fine.count == 36
    with torch.no_grad():
        model.head.sig_proj.weight.fill_(float("nan"))
    broken = recipe.evaluate_slice(state, "dev", [batch(classes=18)])
    assert math.isnan(broken.score) and broken.count == 36
    gate = ValDeltaGate()
    gate.evaluate(SliceScores(step=0, primary=fine.score, slices={"dev": fine}))
    decision = gate.evaluate(SliceScores(step=1, primary=broken.score, slices={"dev": broken}))
    assert decision.breaches and not decision.promote_best


@pytest.mark.parametrize("options", [{"primary_eval_mode": "Raw"}, {"primary_eval_mode": "sinkhorn"},
                                     {"primary_eval_mode": "cavity"}])
def test_an_unknown_or_empty_eval_mode_is_refused(options):
    with pytest.raises(ValueError, match="primary_eval_mode"):
        recipe_and_state(None, **options)


def test_every_real_eval_mode_is_accepted_and_reads_its_own_number():
    model, data = classifier(n_target_classes=18), [batch(rows=180, classes=18)]
    for mode, key in (("raw", "ba_raw"), ("auto", "ba_ortho_dp"), ("cavity", "ba_cavity"), ("suite_auto", "ba_ortho_dp")):
        recipe, state = recipe_and_state(model, primary_eval_mode=mode, cavity_alpha=0.34)
        metric = recipe.evaluate_slice(state, "dev", data)
        assert round(metric.score, 5) == metric.aux[key]
    recipe, state = recipe_and_state(model, primary_eval_mode="suite_auto", cavity_alpha=0.34)
    metric = recipe.evaluate_slice(state, "route_dev", data)
    assert round(metric.score, 5) == metric.aux["ba_raw"]
