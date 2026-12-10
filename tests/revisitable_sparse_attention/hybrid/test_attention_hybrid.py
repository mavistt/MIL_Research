from __future__ import annotations

import torch

from src.models.revisitable_sparse_attention.hybrid.attention import (
    AttentionDerivedHybridSparseAttention,
    copy_dense_attention_weights,
)
from src.models.revisitable_sparse_attention.v0.attention import DenseSelfAttention


def _module(**kwargs):
    return AttentionDerivedHybridSparseAttention(
        dim=32,
        heads=4,
        budget=0.25,
        dropout=0.0,
        selection_seed=17,
        **kwargs,
    )


def test_cls_attention_score_depends_on_cls_and_can_change_topk():
    module = _module(scorer_mode="cls_attention", selection_mode="topk")
    module.eval()
    x = torch.randn(1, 17, 32)
    scores_a = module._score(x)
    x_changed = x.clone()
    x_changed[:, 0] += 20.0
    scores_b = module._score(x_changed)
    assert not torch.allclose(scores_a, scores_b)
    indices_a, *_ = module.select_indices(x, scores_a)
    indices_b, *_ = module.select_indices(x_changed, scores_b)
    assert not torch.equal(indices_a, indices_b)


def test_hybrid_has_exact_unique_budget_and_complement_sampling():
    module = _module(scorer_mode="cls_attention", selection_mode="hybrid")
    module.eval()
    x = torch.randn(2, 33, 32)
    _, trace = module(x, return_trace=True)
    assert trace.selected_patch_count == 8
    assert trace.learned_patch_count == 4
    assert trace.random_patch_count == 4
    for batch in range(2):
        for head in range(4):
            selected = trace.indices[batch, head, 1:]
            learned = trace.learned_patch_indices[batch, head]
            random = trace.random_patch_indices[batch, head]
            assert selected.unique().numel() == selected.numel()
            assert torch.isin(learned, random).sum().item() == 0
            assert torch.equal(selected.sort().values, torch.cat([learned, random]).sort().values)


def test_eval_random_selection_is_deterministic():
    module = _module(scorer_mode="random", selection_mode="random")
    module.eval()
    x = torch.randn(1, 41, 32)
    _, trace_a = module(x, return_trace=True)
    _, trace_b = module(x, return_trace=True)
    assert torch.equal(trace_a.indices, trace_b.indices)


def test_cls_attention_qk_receive_gradients_and_update():
    module = _module(scorer_mode="cls_attention", selection_mode="topk")
    module.train()
    optimizer = torch.optim.Adam(module.parameters(), lr=1e-3)
    x = torch.randn(1, 25, 32)
    before_q = module.q_proj.weight.detach().clone()
    before_k = module.k_proj.weight.detach().clone()
    loss = module(x).square().mean()
    loss.backward()
    assert module.q_proj.weight.grad is not None
    assert module.k_proj.weight.grad is not None
    assert torch.isfinite(module.q_proj.weight.grad).all()
    assert torch.isfinite(module.k_proj.weight.grad).all()
    assert module.q_proj.weight.grad.abs().sum() > 0
    assert module.k_proj.weight.grad.abs().sum() > 0
    optimizer.step()
    assert not torch.equal(before_q, module.q_proj.weight)
    assert not torch.equal(before_k, module.k_proj.weight)


def test_sparse_trace_has_selected_attention_shape_and_no_dense_matrix():
    module = _module(scorer_mode="cls_attention", selection_mode="topk")
    output, trace = module(torch.randn(1, 65, 32), return_trace=True)
    assert output.shape == (1, 65, 32)
    assert trace.attention_shape == (1, 4, 17, 17)
    assert trace.selected_q_shape == (1, 4, 17, 8)
    assert trace.selected_k_shape == (1, 4, 17, 8)
    assert trace.selected_v_shape == (1, 4, 17, 8)
    assert trace.k_all_shape == (1, 4, 65, 8)
    assert trace.full_attention_matrix_materialized is False


def test_budget_one_matches_v0_dense_attention():
    torch.manual_seed(9)
    dense = DenseSelfAttention(dim=32, heads=4, dropout=0.0)
    hybrid = AttentionDerivedHybridSparseAttention(
        dim=32,
        heads=4,
        budget=1.0,
        scorer_mode="cls_attention",
        selection_mode="topk",
    )
    copy_dense_attention_weights(dense, hybrid)
    dense.eval()
    hybrid.eval()
    x = torch.randn(1, 13, 32)
    expected = dense(x)
    actual = hybrid(x)
    assert torch.allclose(expected, actual, atol=1e-6, rtol=1e-6)


def test_random_budget_is_exact_and_unique():
    module = _module(scorer_mode="random", selection_mode="random")
    module.eval()
    _, trace = module(torch.randn(1, 101, 32), return_trace=True)
    assert trace.selected_patch_count == 25
    for head in range(4):
        selected = trace.indices[0, head, 1:]
        assert selected.unique().numel() == 25
