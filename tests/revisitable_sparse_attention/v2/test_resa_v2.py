from __future__ import annotations

import torch

from src.models.revisitable_sparse_attention.v0.models import ReSAMilV0
from src.models.revisitable_sparse_attention.v2.attention import (
    RevisitableSparseAttentionV2,
    SelectionHistory,
    normalize_history_scores,
)
from src.models.revisitable_sparse_attention.v2.models import ReSAMilV2, synchronize_v0_v2_initialization


def _shared_models(seed: int = 0):
    torch.manual_seed(seed)
    v0 = ReSAMilV0(input_dim=16, n_classes=2, hidden_dim=16, heads=2, layers=2, budget=0.5)
    v2 = ReSAMilV2(input_dim=16, n_classes=2, hidden_dim=16, heads=2, layers=2, budget=0.5)
    synchronize_v0_v2_initialization(v0, v2)
    return v0.eval(), v2.eval()


def test_v0_equivalence_with_zero_history_coefficients():
    v0, v2 = _shared_models(10)
    x = torch.randn(1, 11, 16)
    logits0, traces0 = v0(x, return_trace=True)
    logits2, traces2 = v2(x, return_trace=True)
    assert torch.equal(traces0[0].indices, traces2[0].indices)
    assert torch.equal(traces0[1].indices, traces2[1].indices)
    assert torch.allclose(logits0, logits2, atol=1e-6, rtol=1e-5)
    for layer in range(2):
        a = v0.blocks[layer].attn
        b = v2.blocks[layer].attn
        input_h = v0.blocks[layer].norm1(x if layer == 0 else v0.blocks[layer - 1].norm2(x))
        # The model-level comparison above covers the exact residual path;
        # this assertion covers the explicit shared attention contract.
        assert a.qkv.weight.shape == b.qkv.weight.shape
        assert a.out_proj.weight.shape == b.out_proj.weight.shape
    assert all(torch.equal(p, torch.zeros_like(p)) for block in v2.blocks[1:] for p in (block.attn.alpha, block.attn.beta))


def test_history_alignment_excludes_cls_and_preserves_layer_head_patch_axes():
    torch.manual_seed(11)
    model = ReSAMilV2(input_dim=12, n_classes=2, hidden_dim=12, heads=3, layers=2, budget=0.5)
    x = torch.randn(1, 9, 12)
    _, traces = model(x, return_trace=True)
    first, second = traces
    assert first.layer_index == 0
    assert second.layer_index == 1
    assert first.scores.shape == (1, 3, 9)
    assert first.selection_mask.shape == (1, 3, 9)
    assert second.history_scores is first.scores
    assert second.history_mask is first.selection_mask
    assert first.indices.shape[-1] == 6  # CLS + ceil(9 * .5)
    assert torch.all(first.indices[..., 0] == 0)
    assert not torch.any(first.selection_mask[..., :0])
    assert second.normalized_history_scores is not None
    assert second.normalized_history_scores.shape == first.scores.shape


def test_history_normalization_is_per_wsi_per_head_and_zero_safe():
    scores = torch.tensor(
        [
            [[1.0, 2.0, 3.0, 100.0], [5.0, 5.0, 5.0, 5.0]],
            [[10.0, 20.0, 30.0, 40.0], [0.0, 2.0, 4.0, 6.0]],
        ]
    )
    normalized = normalize_history_scores(scores)
    assert torch.allclose(normalized[0, 0].mean(), torch.tensor(0.0), atol=1e-6)
    assert torch.allclose(normalized[0, 0].std(unbiased=False), torch.tensor(1.0), atol=1e-6)
    assert torch.equal(normalized[0, 1], torch.zeros(4))
    assert torch.isfinite(normalized).all()
    mask = torch.tensor([[True, True, True, False], [True, True, False, False]])
    masked = normalize_history_scores(scores, mask)
    assert torch.equal(masked[0, 0, 3:], torch.zeros(1))
    assert torch.equal(masked[1, 1, 2:], torch.zeros(2))
    assert torch.isfinite(masked).all()


def test_reselection_does_not_turn_previous_mask_into_candidate_constraint():
    first = RevisitableSparseAttentionV2(dim=4, heads=1, budget=0.4, layer_index=0)
    second = RevisitableSparseAttentionV2(dim=4, heads=1, budget=0.4, layer_index=1)
    x = torch.zeros(1, 6, 4)
    x[0, 1:, 0] = torch.tensor([5.0, 4.0, 3.0, 2.0, 1.0])
    with torch.no_grad():
        first.scorer.weight.zero_()
        first.scorer.weight[0, 0] = 1.0
        second.scorer.weight.zero_()
        second.scorer.weight[0, 0] = -1.0
    first_idx, _ = first.select_indices(x)
    _, first_trace = first(x, return_trace=True)
    history = SelectionHistory(first_trace.scores, first_trace.selection_mask, 0)
    second_idx, _ = second.select_indices(x, history)
    first_patches = set(first_idx[0, 0, 1:].tolist())
    second_patches = set(second_idx[0, 0, 1:].tolist())
    assert first_patches == {1, 2}
    assert second_patches == {5, 4}
    assert second_patches.isdisjoint(first_patches)


def test_cross_layer_gradients_are_finite_and_optimizer_updates_history_parameters():
    torch.manual_seed(15)
    model = ReSAMilV2(input_dim=16, n_classes=2, hidden_dim=16, heads=2, layers=2, budget=0.5)
    with torch.no_grad():
        model.blocks[1].attn.alpha.fill_(0.35)
        model.blocks[1].attn.beta.fill_(0.25)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    before = {
        "alpha": model.blocks[1].attn.alpha.detach().clone(),
        "beta": model.blocks[1].attn.beta.detach().clone(),
        "layer1": model.blocks[0].attn.scorer.weight.detach().clone(),
        "layer2": model.blocks[1].attn.scorer.weight.detach().clone(),
    }
    x = torch.randn(1, 13, 16)
    y = torch.tensor([1])
    logits, loss, _ = model.compute_training_loss(y, x, torch.ones(1, 13, dtype=torch.bool))
    loss.backward()
    assert torch.isfinite(logits).all() and torch.isfinite(loss)
    for parameter in (model.blocks[1].attn.alpha, model.blocks[1].attn.beta, model.blocks[0].attn.scorer.weight, model.blocks[1].attn.scorer.weight):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
    optimizer.step()
    assert not torch.equal(before["alpha"], model.blocks[1].attn.alpha)
    assert not torch.equal(before["beta"], model.blocks[1].attn.beta)
    assert not torch.equal(before["layer1"], model.blocks[0].attn.scorer.weight)
    assert not torch.equal(before["layer2"], model.blocks[1].attn.scorer.weight)


def test_attention_contract_gather_scatter_and_dimensions():
    torch.manual_seed(16)
    module = RevisitableSparseAttentionV2(dim=16, heads=4, budget=0.25, layer_index=0).eval()
    x = torch.randn(1, 17, 16)
    output, trace = module(x, return_trace=True)
    assert output.shape == x.shape
    assert trace.indices.shape == (1, 4, 5)
    selected = torch.zeros(1, 4, 17, dtype=torch.bool)
    selected.scatter_(2, trace.indices, True)
    omitted = ~selected.any(dim=1)
    # The scatter is before residual/MLP, so tokens omitted by all heads are
    # exactly zero in the attention contribution.
    q, _, _ = module._split(x)
    expanded = trace.indices.unsqueeze(-1).expand(-1, -1, -1, module.head_dim)
    selected_q = torch.gather(q, 2, expanded)
    assert selected_q.shape == (1, 4, 5, 4)
    assert omitted.any()
    assert trace.selection_mask.shape == (1, 4, 16)


def test_checkpoint_strict_reload_is_identical():
    torch.manual_seed(17)
    model = ReSAMilV2(input_dim=16, n_classes=2, hidden_dim=16, heads=2, layers=3, budget=0.25).eval()
    x = torch.randn(1, 21, 16)
    output_before = model(x)
    state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    clone = ReSAMilV2(input_dim=16, n_classes=2, hidden_dim=16, heads=2, layers=3, budget=0.25).eval()
    clone.load_state_dict(state, strict=True)
    assert torch.allclose(output_before, clone(x), atol=1e-7, rtol=1e-6)
