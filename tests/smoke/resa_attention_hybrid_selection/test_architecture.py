from __future__ import annotations

import torch

from src.models.revisitable_sparse_attention.hybrid.attention import (
    AttentionDerivedHybridSparseAttention,
    copy_dense_attention_weights,
)
from src.models.revisitable_sparse_attention.v0.attention import DenseSelfAttention


def _attention(**kwargs):
    return AttentionDerivedHybridSparseAttention(
        dim=32,
        heads=4,
        budget=0.25,
        dropout=0.0,
        selection_seed=17,
        **kwargs,
    )


def test_forward_shape_and_sparse_trace_contract():
    module = _attention(scorer_mode="cls_attention", selection_mode="hybrid")
    output, trace = module(torch.randn(2, 65, 32), return_trace=True)
    assert output.shape == (2, 65, 32)
    assert trace.selected_patch_count == 16
    assert trace.learned_patch_count == 8
    assert trace.random_patch_count == 8
    assert trace.k_all_shape == (2, 4, 65, 8)
    assert trace.selected_q_shape == (2, 4, 17, 8)
    assert trace.attention_shape == (2, 4, 17, 17)
    assert trace.full_attention_matrix_materialized is False
    assert trace.key_projection_scope == "all_tokens_for_cls_scoring"


def test_hybrid_selection_is_unique_and_samples_only_from_complement():
    module = _attention(scorer_mode="cls_attention", selection_mode="hybrid")
    module.eval()
    _, trace = module(torch.randn(2, 33, 32), return_trace=True)
    for batch in range(2):
        for head in range(4):
            selected = trace.indices[batch, head, 1:]
            learned = trace.learned_patch_indices[batch, head]
            random = trace.random_patch_indices[batch, head]
            assert selected.numel() == 8
            assert selected.unique().numel() == selected.numel()
            assert torch.isin(learned, random).sum().item() == 0
            assert torch.equal(torch.cat([learned, random]).sort().values, selected.sort().values)


def test_eval_selection_is_deterministic_and_training_randomness_is_allowed():
    module = _attention(scorer_mode="cls_attention", selection_mode="hybrid")
    module.eval()
    x = torch.randn(1, 41, 32)
    _, first = module(x, return_trace=True)
    _, second = module(x, return_trace=True)
    assert torch.equal(first.indices, second.indices)

    module.train()
    torch.manual_seed(1)
    _, train_first = module(x, return_trace=True)
    torch.manual_seed(2)
    _, train_second = module(x, return_trace=True)
    assert not torch.equal(train_first.random_patch_indices, train_second.random_patch_indices)


def test_attention_derived_qk_gradients_reach_parameters_and_update():
    module = _attention(scorer_mode="cls_attention", selection_mode="topk")
    module.train()
    optimizer = torch.optim.Adam(module.parameters(), lr=1e-3)
    before_q = module.q_proj.weight.detach().clone()
    before_k = module.k_proj.weight.detach().clone()
    loss = module(torch.randn(1, 25, 32)).square().mean()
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


def test_cls_query_change_changes_attention_scores():
    module = _attention(scorer_mode="cls_attention", selection_mode="topk")
    x = torch.randn(1, 25, 32)
    scores_a = module._score(x)
    changed = x.clone()
    changed[:, 0] += 20.0
    scores_b = module._score(changed)
    assert not torch.allclose(scores_a, scores_b)


def test_budget_one_has_dense_forward_parity():
    torch.manual_seed(9)
    dense = DenseSelfAttention(dim=32, heads=4, dropout=0.0)
    sparse = _attention(scorer_mode="cls_attention", selection_mode="topk")
    sparse.budget = 1.0
    copy_dense_attention_weights(dense, sparse)
    dense.eval()
    sparse.eval()
    x = torch.randn(1, 13, 32)
    assert torch.allclose(dense(x), sparse(x), atol=1e-6, rtol=1e-6)


def test_linear_and_random_variants_keep_exact_budget():
    for scorer, selection in (("linear", "hybrid"), ("random", "random")):
        module = _attention(scorer_mode=scorer, selection_mode=selection)
        _, trace = module(torch.randn(1, 101, 32), return_trace=True)
        assert trace.selected_patch_count == 25
        assert trace.indices[0, :, 1:].unique(dim=-1).shape[-1] == 25
        assert trace.full_attention_matrix_materialized is False
