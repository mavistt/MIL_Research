# ReSA-MIL v0 Post-Review Gradient Audit

The scorer bias was removed because it is a common per-head shift over all
patches and cannot affect either Top-K or the score softmax. The post-review
audit therefore checks only scorer weight gradients.

Artifact: `phase2b_artifacts/resa_mil_v0_gradient_audit_post_review.json`.

Results on a 3-layer, 4-head synthetic ReSA model:

| Layer | Weight grad norm | Head grad norms nonzero | Parameter changed |
|---:|---:|---|---|
| 0 | 0.04231 | 4/4 | Yes |
| 1 | 0.05684 | 4/4 | Yes |
| 2 | 0.01985 | 4/4 | Yes |

All gradients were finite and the hard Top-K forward rule remained
deterministic. The straight-through softmax surrogate is explicitly a biased
backward estimator; it does not make the discrete arg-top-k index operation
mathematically differentiable.

