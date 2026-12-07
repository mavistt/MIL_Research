from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from src.models.revisitable_sparse_attention.v0 import ReSAMilV0
from src.models.revisitable_sparse_attention.v0.attention import RevisitableSparseAttention
from src.models.revisitable_sparse_attention.v1.attention import GlobalConditionedRevisitableSparseAttention
from src.models.revisitable_sparse_attention.v1 import ReSAMilV01


def _copy_shared_v0_weights(v0: torch.nn.Module, v01: torch.nn.Module) -> None:
    target = v01.state_dict()
    source = v0.state_dict()
    for key, value in source.items():
        if key in target and target[key].shape == value.shape:
            target[key].copy_(value)
    v01.load_state_dict(target)


def test_gamma_zero_matches_v0_attention_outputs_and_indices() -> None:
    torch.manual_seed(4)
    v0 = ReSAMilV0(input_dim=6, hidden_dim=8, heads=2, layers=2, budget=0.5).eval()
    v01 = ReSAMilV01(input_dim=6, hidden_dim=8, heads=2, layers=2, budget=0.5, interaction_init=0.1).eval()
    _copy_shared_v0_weights(v0, v01)
    with torch.no_grad():
        for block in v01.blocks:
            block.attn.interaction_scale.zero_()
    x = torch.randn(1, 7, 6)
    with torch.no_grad():
        y0, t0 = v0(x, return_trace=True)
        y1, t1 = v01(x, return_trace=True)
    assert torch.equal(t0[0].indices, t1[0].indices)
    assert torch.equal(t0[1].indices, t1[1].indices)
    assert torch.allclose(y0, y1, atol=1e-6, rtol=1e-6)


def test_gamma_zero_matches_v0_attention_output_directly() -> None:
    """The scorer-only V1 change must preserve the V0 attention contract."""
    torch.manual_seed(41)
    v0 = RevisitableSparseAttention(dim=16, heads=2, budget=0.5, dropout=0.0).eval()
    v01 = GlobalConditionedRevisitableSparseAttention(
        dim=16, heads=2, budget=0.5, dropout=0.0, interaction_init=0.1
    ).eval()
    with torch.no_grad():
        v01.qkv.load_state_dict(v0.qkv.state_dict())
        v01.out_proj.load_state_dict(v0.out_proj.state_dict())
        v01.scorer.load_state_dict(v0.scorer.state_dict())
        v01.interaction_scale.zero_()
    x = torch.randn(1, 11, 16)
    with torch.no_grad():
        y0, trace0 = v0(x, return_trace=True)
        y1, trace1 = v01(x, return_trace=True)
    assert torch.equal(trace0.indices, trace1.indices)
    assert torch.allclose(y0, y1, atol=1e-6, rtol=1e-6)


def test_patch_cls_interaction_changes_topk() -> None:
    torch.manual_seed(5)
    model = ReSAMilV01(input_dim=4, hidden_dim=4, heads=1, layers=1, budget=0.4, interaction_init=1.0).eval()
    attn = model.blocks[0].attn
    with torch.no_grad():
        attn.scorer.weight.zero_()
        attn.patch_interaction.weight.zero_()
        attn.global_interaction.weight.zero_()
        attn.patch_interaction.weight[0, 0] = 1.0
        attn.global_interaction.weight[0, 0] = 1.0
        attn.interaction_scale.fill_(1.0)
    x_a = torch.zeros(1, 6, 4)
    x_b = x_a.clone()
    x_a[:, 1:, 0] = torch.tensor([5.0, 4.0, 3.0, 2.0, 1.0])
    x_b[:, 1:, 0] = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    x_a[:, 0, 0] = 1.0
    x_b[:, 0, 0] = 1.0
    idx_a, _ = attn.select_indices(x_a)
    idx_b, _ = attn.select_indices(x_b)
    assert not torch.equal(idx_a, idx_b)


def test_v01_heads_use_independent_topk_scores() -> None:
    torch.manual_seed(44)
    module = GlobalConditionedRevisitableSparseAttention(
        dim=4, heads=2, budget=0.5, dropout=0.0, interaction_init=0.1
    ).eval()
    with torch.no_grad():
        module.scorer.weight.zero_()
        module.scorer.weight[0, 0] = 1.0
        module.scorer.weight[1, 0] = -1.0
        module.patch_interaction.weight.zero_()
        module.global_interaction.weight.zero_()
        module.interaction_scale.zero_()
    x = torch.zeros(1, 5, 4)
    x[:, 1:, 0] = torch.tensor([5.0, 4.0, 3.0, 2.0])
    indices, _ = module.select_indices(x)
    assert not torch.equal(indices[:, 0, 1:], indices[:, 1, 1:])


def test_v01_new_parameters_receive_finite_gradients_and_update() -> None:
    torch.manual_seed(6)
    model = ReSAMilV01(input_dim=5, hidden_dim=8, heads=2, layers=2, budget=0.5, interaction_init=0.1)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    x = torch.randn(1, 9, 5)
    mask = torch.ones(1, 9, dtype=torch.bool)
    y = torch.tensor([1])
    before = [p.detach().clone() for name, p in model.named_parameters() if any(k in name for k in ("patch_interaction", "global_interaction", "interaction_scale"))]
    logits, loss, _ = model.compute_training_loss(y, x, mask)
    assert torch.isfinite(logits).all() and torch.isfinite(loss)
    loss.backward()
    selected = [(name, p) for name, p in model.named_parameters() if any(k in name for k in ("patch_interaction", "global_interaction", "interaction_scale"))]
    assert selected
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for _, p in selected)
    assert any(float(p.grad.abs().sum()) > 0.0 for _, p in selected)
    optimizer.step()
    after = [p.detach().clone() for _, p in selected]
    assert any(not torch.equal(a, b) for a, b in zip(before, after))


def test_v01_attention_contract_preserves_cls_indices_and_full_sequence() -> None:
    torch.manual_seed(42)
    module = GlobalConditionedRevisitableSparseAttention(
        dim=32, heads=4, budget=0.25, dropout=0.0, interaction_init=0.1
    ).eval()
    x = torch.randn(1, 17, 32)
    output, trace = module(x, return_trace=True)
    indices = trace.indices
    assert output.shape == x.shape
    assert indices.shape == (1, 4, 5)
    assert torch.all(indices[:, :, 0] == 0)
    assert int(indices.min()) >= 0
    assert int(indices.max()) < x.shape[1]
    assert torch.all(indices[:, :, 1:] > 0)
    assert torch.all(indices[:, :, 2:] > indices[:, :, 1:-1])
    selected = torch.zeros(1, 4, x.shape[1], dtype=torch.bool)
    selected.scatter_(2, indices, True)
    omitted_by_all_heads = ~selected.any(dim=1)
    assert omitted_by_all_heads.any()
    omitted_values = output.masked_select(omitted_by_all_heads.unsqueeze(-1))
    assert torch.equal(omitted_values, torch.zeros_like(omitted_values))


def test_v01_checkpoint_strict_round_trip_preserves_logits() -> None:
    torch.manual_seed(43)
    model = ReSAMilV01(input_dim=12, n_classes=2, hidden_dim=16, heads=2, layers=2, budget=0.25)
    x = torch.randn(1, 13, 12)
    with torch.no_grad():
        expected = model(x)
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "v01_smoke.pt"
        torch.save({"model": model.state_dict()}, checkpoint)
        clone = ReSAMilV01(input_dim=12, n_classes=2, hidden_dim=16, heads=2, layers=2, budget=0.25)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        clone.load_state_dict(payload["model"], strict=True)
        with torch.no_grad():
            actual = clone(x)
    assert torch.allclose(expected, actual, atol=1e-7, rtol=1e-7)

