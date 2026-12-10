from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from torch.autograd.graph import saved_tensors_hooks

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


def _reference_headwise_projection(states: torch.Tensor, projection: torch.nn.Linear, heads: int) -> torch.Tensor:
    batch, _, length, dim = states.shape
    full = F.linear(states.reshape(batch * heads * length, dim), projection.weight, projection.bias)
    full = full.reshape(batch, heads, length, heads, dim // heads)
    return torch.stack([full[:, head, :, head, :] for head in range(heads)], dim=1)


def test_headwise_projection_matches_legacy_diagonal_and_gradients():
    module = _attention(scorer_mode="cls_attention", selection_mode="topk")
    torch.manual_seed(123)
    projection_a = torch.nn.Linear(32, 32)
    projection_b = copy.deepcopy(projection_a)
    states_a = torch.randn(2, 4, 7, 32, requires_grad=True)
    states_b = states_a.detach().clone().requires_grad_(True)
    actual = module._selected_projection(states_a, projection_a)
    expected = _reference_headwise_projection(states_b, projection_b, heads=4)
    assert actual.shape == (2, 4, 7, 8)
    assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-6)
    actual.square().sum().backward()
    expected.square().sum().backward()
    assert torch.allclose(states_a.grad, states_b.grad, atol=1e-6, rtol=1e-6)
    assert torch.allclose(projection_a.weight.grad, projection_b.weight.grad, atol=1e-6, rtol=1e-6)
    assert torch.allclose(projection_a.bias.grad, projection_b.bias.grad, atol=1e-6, rtol=1e-6)


def test_selected_gather_does_not_save_full_head_expansion():
    module = _attention(scorer_mode="cls_attention", selection_mode="hybrid")
    x = torch.randn(2, 65, 32, requires_grad=True)
    saved_shapes = []

    def pack(tensor):
        saved_shapes.append(tuple(tensor.shape))
        return tensor

    with saved_tensors_hooks(pack, lambda tensor: tensor):
        module(x).square().mean().backward()
    assert (2, 4, 65, 32) not in saved_shapes


def test_normal_forward_has_no_synchronizing_trace_and_profile_is_explicit():
    module = _attention(scorer_mode="cls_attention", selection_mode="topk")
    _, normal_trace = module(torch.randn(1, 25, 32), return_trace=True)
    assert normal_trace.profiling_enabled is False
    assert normal_trace.qkv_projection_seconds == 0.0
    _, profiled_trace = module(torch.randn(1, 25, 32), return_trace=True, profile=True)
    assert profiled_trace.profiling_enabled is True


def test_scoring_ste_adds_selection_path_gradient_with_fixed_indices():
    ste = _attention(scorer_mode="cls_attention", selection_mode="topk")
    detached = copy.deepcopy(ste)
    detached.selection_gradient = "detached"
    ste.eval()
    detached.eval()
    x = torch.randn(1, 33, 32)
    scores = ste._score(x)
    ste_indices, ste_gate, *_ = ste.select_indices(x, scores)
    detached_indices, detached_gate, *_ = detached.select_indices(x, scores.detach())
    assert torch.equal(ste_indices, detached_indices)
    ste_gate[:, :, 1:].sum().backward()
    (detached_gate.sum() + detached.q_proj.weight.sum() * 0.0).backward()
    assert ste.q_proj.weight.grad is not None
    assert ste.k_proj.weight.grad is not None
    assert ste.q_proj.weight.grad.norm() > 0
    assert detached.q_proj.weight.grad is not None
    assert detached.q_proj.weight.grad.norm() == 0
    assert detached.k_proj.weight.grad is None or detached.k_proj.weight.grad.norm() == 0


def test_eval_random_stream_uses_slide_layer_head_and_seed():
    module = _attention(scorer_mode="random", selection_mode="random")
    module.eval()
    x = torch.randn(1, 65, 32)
    _, same_a = module(x, return_trace=True, slide_ids="slide-A")
    _, same_b = module(x, return_trace=True, slide_ids="slide-A")
    _, other = module(x, return_trace=True, slide_ids="slide-B")
    assert torch.equal(same_a.indices, same_b.indices)
    assert not torch.equal(same_a.random_patch_indices, other.random_patch_indices)
