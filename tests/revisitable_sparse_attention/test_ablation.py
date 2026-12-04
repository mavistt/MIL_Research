from __future__ import annotations

import torch

from src.models.revisitable_sparse_attention.ablation.core import AblationReSAMilV0, build_model
from src.models.revisitable_sparse_attention.v0.models import DenseTransformerMIL, ReSAMilV0, synchronize_dense_resa_initialization


def _data():
    torch.manual_seed(101)
    return torch.randn(1, 17, 16), torch.ones(1, 17, dtype=torch.bool)


def test_default_ablation_strictly_matches_v0():
    torch.manual_seed(5)
    old = ReSAMilV0(input_dim=16, n_classes=2, hidden_dim=16, heads=4, layers=2, budget=0.25).eval()
    new = AblationReSAMilV0(input_dim=16, n_classes=2, hidden_dim=16, heads=4, layers=2, budget=0.25).eval()
    new.load_state_dict(old.state_dict(), strict=True)
    x, mask = _data()
    old_logits, old_trace = old(x, mask, return_trace=True)
    new_logits, new_trace = new(x, mask, return_trace=True)
    assert torch.equal(old_trace[0].indices, new_trace[0].indices)
    assert torch.equal(old_trace[1].indices, new_trace[1].indices)
    assert torch.allclose(old_logits, new_logits, atol=1e-6, rtol=1e-5)


def test_static_reuses_first_layer_indices_and_keeps_length():
    torch.manual_seed(6)
    model = AblationReSAMilV0(input_dim=16, n_classes=2, hidden_dim=16, heads=4, layers=2, budget=0.25, policy_name="static").eval()
    logits, traces = model(*_data(), return_trace=True)
    assert logits.shape == (1, 2)
    assert torch.equal(traces[0].indices, traces[1].indices)
    assert traces[0].indices.shape == traces[1].indices.shape


def test_shared_uses_one_index_set_per_layer():
    torch.manual_seed(7)
    model = AblationReSAMilV0(input_dim=16, n_classes=2, hidden_dim=16, heads=4, layers=2, budget=0.25, policy_name="shared").eval()
    _, traces = model(*_data(), return_trace=True)
    for trace in traces:
        for head in range(1, 4):
            assert torch.equal(trace.indices[:, 0], trace.indices[:, head])


def test_uniform_random_is_deterministic_and_uses_valid_indices():
    torch.manual_seed(8)
    model = AblationReSAMilV0(input_dim=16, n_classes=2, hidden_dim=16, heads=4, layers=2, budget=0.25, policy_name="uniform_random").eval()
    x, mask = _data()
    context = {"seed": 0, "slide_ids": ["slide-a"]}
    _, first = model(x, mask, context=context, return_trace=True)
    _, second = model(x, mask, context=context, return_trace=True)
    for a, b in zip(first, second):
        assert torch.equal(a.indices, b.indices)
        assert int(a.indices.max()) < x.shape[1] + 1


def test_frozen_scorer_does_not_update_but_backbone_does():
    torch.manual_seed(9)
    model = AblationReSAMilV0(input_dim=16, n_classes=2, hidden_dim=16, heads=4, layers=2, budget=0.25, policy_name="frozen_scorer")
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.05)
    before_scorer = [block.attn.scorer.weight.detach().clone() for block in model.blocks]
    before_proj = model.proj.weight.detach().clone()
    x, mask = _data()
    logits, loss, _ = model.compute_training_loss(torch.tensor([1]), x, mask)
    loss.backward()
    optimizer.step()
    assert all(block.attn.scorer.weight.grad is None for block in model.blocks)
    assert all(torch.equal(old, block.attn.scorer.weight) for old, block in zip(before_scorer, model.blocks))
    assert not torch.equal(before_proj, model.proj.weight)


def test_budget_one_matches_dense_attention_path():
    torch.manual_seed(10)
    dense = DenseTransformerMIL(input_dim=16, n_classes=2, hidden_dim=16, heads=4, layers=2).eval()
    resa = ReSAMilV0(input_dim=16, n_classes=2, hidden_dim=16, heads=4, layers=2, budget=1.0).eval()
    synchronize_dense_resa_initialization(dense, resa)
    ablation = AblationReSAMilV0(input_dim=16, n_classes=2, hidden_dim=16, heads=4, layers=2, budget=1.0).eval()
    ablation.load_state_dict(resa.state_dict(), strict=True)
    x, mask = _data()
    assert torch.allclose(dense(x, mask), ablation(x, mask), atol=1e-5, rtol=1e-5)


def test_all_policies_backward_are_finite():
    for policy in ("learned_dynamic_independent", "static", "shared", "uniform_random"):
        torch.manual_seed(20)
        model = AblationReSAMilV0(input_dim=16, n_classes=2, hidden_dim=16, heads=4, layers=2, budget=0.25, policy_name=policy)
        x, mask = _data()
        logits, loss, _ = model.compute_training_loss(torch.tensor([0]), x, mask, context={"seed": 0, "slide_ids": ["s"]})
        loss.backward()
        assert torch.isfinite(logits).all()
        assert torch.isfinite(loss)


def test_ablation_initialization_matches_original_resa_path():
    import yaml
    from pathlib import Path
    from src.models.revisitable_sparse_attention.v0.models import DenseTransformerMIL, ReSAMilV0, synchronize_dense_resa_initialization

    cfg = yaml.safe_load(Path("configs/experiments/revisitable_sparse_attention/ablation/nsclc_m2_frozen_scorer.yaml").read_text())
    torch.manual_seed(123)
    dense = DenseTransformerMIL(input_dim=1536, n_classes=2, hidden_dim=256, heads=8, layers=2, mlp_ratio=4.0, dropout=0.0)
    original = ReSAMilV0(input_dim=1536, n_classes=2, hidden_dim=256, heads=8, layers=2, mlp_ratio=4.0, dropout=0.0, budget=0.25, selection_temperature=1.0)
    synchronize_dense_resa_initialization(dense, original)
    torch.manual_seed(123)
    ablation = build_model(cfg)
    for key, value in original.state_dict().items():
        assert torch.equal(value, ablation.state_dict()[key]), key


def test_all_policies_share_backbone_initialization_but_random_freezes_scorer():
    import yaml
    from pathlib import Path

    base = yaml.safe_load(Path("configs/experiments/revisitable_sparse_attention/ablation/nsclc_m2_frozen_scorer.yaml").read_text())
    models = []
    for policy in ("frozen_scorer", "static", "shared", "uniform_random"):
        cfg = yaml.safe_load(Path("configs/experiments/revisitable_sparse_attention/ablation/nsclc_m2_frozen_scorer.yaml").read_text())
        cfg["model"]["policy"] = policy
        torch.manual_seed(456)
        models.append(build_model(cfg))
    for key in models[0].state_dict():
        assert all(torch.equal(models[0].state_dict()[key], model.state_dict()[key]) for model in models[1:]), key
    assert all(not block.attn.scorer.weight.requires_grad for block in models[0].blocks)
    assert all(not block.attn.scorer.weight.requires_grad for block in models[-1].blocks)
