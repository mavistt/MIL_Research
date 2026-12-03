from __future__ import annotations

import torch
import pytest

from src.models.revisitable_sparse_attention.v0.attention import DenseSelfAttention, RevisitableSparseAttention
from src.models.revisitable_sparse_attention.v0.models import DenseTransformerMIL, ReSAMilV0, synchronize_dense_resa_initialization


def test_resa_selects_cls_and_scatter_restores_length():
    torch.manual_seed(1)
    module = RevisitableSparseAttention(dim=32, heads=4, budget=0.25)
    x = torch.randn(2, 17, 32)
    output, trace = module(x, return_trace=True)
    assert output.shape == x.shape
    assert trace.indices.shape == (2, 4, 5)  # CLS + ceil(16 * .25)
    assert torch.all(trace.indices[:, :, 0] == 0)
    assert int(trace.indices.max()) < x.shape[1]


def test_sorted_st_gate_probabilities_align_with_sorted_token_indices():
    torch.manual_seed(11)
    module = RevisitableSparseAttention(dim=8, heads=2, budget=0.5)
    x = torch.randn(1, 9, 8)
    indices, _, _, soft_gate = module._select_with_straight_through_gate(x)
    scores = module.scorer(x[:, 1:]).transpose(1, 2)
    unsorted = scores.topk(4, dim=-1, largest=True, sorted=False).indices
    sorted_patch = unsorted.sort(dim=-1).values
    expected_indices = torch.cat([torch.zeros(1, 2, 1, dtype=torch.long), sorted_patch + 1], dim=-1)
    expected_probabilities = torch.gather(torch.softmax(scores, dim=-1), -1, sorted_patch)
    assert torch.equal(indices, expected_indices)
    assert torch.allclose(soft_gate[..., 1:], expected_probabilities)


def test_unselected_attention_output_is_zero_before_residual():
    torch.manual_seed(2)
    module = RevisitableSparseAttention(dim=16, heads=2, budget=0.25)
    x = torch.randn(1, 9, 16)
    q, k, v = module._split(x)
    indices, _ = module.select_indices(x)
    expanded = indices.unsqueeze(-1).expand(-1, -1, -1, module.head_dim)
    selected = torch.nn.functional.scaled_dot_product_attention(torch.gather(q, 2, expanded), torch.gather(k, 2, expanded), torch.gather(v, 2, expanded))
    full = torch.zeros_like(q)
    full.scatter_(2, expanded, selected)
    unselected = torch.ones(1, 2, 9, dtype=torch.bool)
    unselected.scatter_(2, indices, False)
    assert torch.allclose(full.masked_select(unselected.unsqueeze(-1)), torch.zeros_like(full.masked_select(unselected.unsqueeze(-1))))


def test_different_heads_and_layers_can_reselect_different_tokens():
    torch.manual_seed(3)
    first = RevisitableSparseAttention(dim=16, heads=2, budget=0.5)
    second = RevisitableSparseAttention(dim=16, heads=2, budget=0.5)
    with torch.no_grad():
        first.scorer.weight[0].fill_(1.0)
        first.scorer.weight[1].fill_(-1.0)
        second.scorer.weight[0].fill_(-1.0)
        second.scorer.weight[1].fill_(1.0)
    x = torch.randn(1, 9, 16)
    first_idx, _ = first.select_indices(x)
    second_idx, _ = second.select_indices(x)
    assert not torch.equal(first_idx[:, 0], first_idx[:, 1])
    assert not torch.equal(first_idx, second_idx)


def test_budget_one_matches_dense_attention_when_weights_match():
    torch.manual_seed(4)
    dense = DenseSelfAttention(dim=32, heads=4, dropout=0.0).eval()
    sparse = RevisitableSparseAttention(dim=32, heads=4, budget=1.0, dropout=0.0).eval()
    sparse.qkv.load_state_dict(dense.qkv.state_dict())
    sparse.out_proj.load_state_dict(dense.out_proj.state_dict())
    x = torch.randn(1, 13, 32)
    dense_out = dense(x)
    sparse_out = sparse(x)
    assert torch.allclose(dense_out, sparse_out, atol=1e-6, rtol=1e-5)


def test_forward_scatter_is_strict_zero_for_tokens_unselected_by_all_heads():
    torch.manual_seed(12)
    module = RevisitableSparseAttention(dim=16, heads=2, budget=0.25, dropout=0.0).eval()
    x = torch.randn(1, 17, 16)
    output, trace = module(x, return_trace=True)
    selected = torch.zeros(1, 2, 17, dtype=torch.bool)
    selected.scatter_(2, trace.indices, True)
    omitted_by_all_heads = ~selected.any(dim=1)
    assert omitted_by_all_heads.any()
    assert torch.equal(output.masked_select(omitted_by_all_heads.unsqueeze(-1)), torch.zeros_like(output.masked_select(omitted_by_all_heads.unsqueeze(-1))))


def test_resa_dense_forward_backward_and_checkpoint():
    torch.manual_seed(5)
    dense = DenseTransformerMIL(input_dim=32, n_classes=2, hidden_dim=32, heads=4, layers=2)
    resa = ReSAMilV0(input_dim=32, n_classes=2, hidden_dim=32, heads=4, layers=2, budget=0.25)
    x = torch.randn(1, 20, 32)
    mask = torch.ones(1, 20, dtype=torch.bool)
    y = torch.tensor([1])
    for model in (dense, resa):
        logits, loss, _ = model.compute_training_loss(y, x, mask)
        assert logits.shape == (1, 2)
        assert torch.isfinite(loss)
        loss.backward()
        assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())
        state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        clone = type(model)(input_dim=32, n_classes=2, hidden_dim=32, heads=4, layers=2, **({"budget": 0.25} if isinstance(model, ReSAMilV0) else {}))
        clone.load_state_dict(state)
        assert torch.isfinite(clone(x, mask)).all()


def test_model_exposes_layerwise_headwise_reselection_trace():
    torch.manual_seed(6)
    model = ReSAMilV0(input_dim=24, n_classes=2, hidden_dim=24, heads=3, layers=3, budget=0.25)
    x = torch.randn(1, 33, 24)
    logits, traces = model(x, return_trace=True)
    assert logits.shape == (1, 2)
    assert len(traces) == 3
    assert all(trace.indices.shape == (1, 3, 10) for trace in traces)  # CLS + ceil(33 * .25)
    assert all(torch.all(trace.indices[:, :, 0] == 0) for trace in traces)
    assert any(not torch.equal(traces[0].indices, trace.indices) for trace in traces[1:])


def test_scorer_gradients_are_finite_nonzero_and_update_after_step():
    torch.manual_seed(7)
    model = ReSAMilV0(input_dim=24, n_classes=2, hidden_dim=24, heads=3, layers=2, budget=0.25)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    x = torch.randn(1, 25, 24)
    y = torch.tensor([1])
    before = [block.attn.scorer.weight.detach().clone() for block in model.blocks]
    logits, loss, _ = model.compute_training_loss(y, x, torch.ones(1, 25, dtype=torch.bool))
    loss.backward()
    for block in model.blocks:
        gradient = block.attn.scorer.weight.grad
        assert block.attn.scorer.bias is None
        assert gradient is not None
        assert torch.isfinite(gradient).all()
        assert torch.linalg.vector_norm(gradient) > 0
        assert all(torch.linalg.vector_norm(head_gradient) > 0 for head_gradient in gradient)
    optimizer.step()
    for old, block in zip(before, model.blocks):
        assert not torch.equal(old, block.attn.scorer.weight.detach())


@pytest.mark.parametrize("patch_count", [2, 9, 31, 67])
def test_scorer_gradient_path_is_stable_for_multiple_bag_lengths(patch_count: int):
    torch.manual_seed(8 + patch_count)
    model = ReSAMilV0(input_dim=16, n_classes=2, hidden_dim=16, heads=2, layers=2, budget=0.25)
    x = torch.randn(1, patch_count, 16)
    logits = model(x)
    logits.square().mean().backward()
    assert torch.isfinite(logits).all()
    assert all(block.attn.scorer.weight.grad is not None for block in model.blocks)


def test_dense_and_resa_share_backbone_initialization_but_not_scorer():
    torch.manual_seed(13)
    dense = DenseTransformerMIL(input_dim=16, n_classes=2, hidden_dim=16, heads=2, layers=2)
    resa = ReSAMilV0(input_dim=16, n_classes=2, hidden_dim=16, heads=2, layers=2, budget=0.25)
    shared = synchronize_dense_resa_initialization(dense, resa)
    assert shared
    for key in shared:
        assert torch.equal(dense.state_dict()[key], resa.state_dict()[key])
    assert not any(key.endswith("scorer.weight") for key in shared)
