# Decision records
## DR-001 — Leakage control
Context: refund and delivery outcomes occur after order placement. Decision: exclude refund_issued and delivery_time_min from order-time features. Consequence: lower but honest predictive performance.
## DR-002 — Rare-event threshold
Context: false negatives cost INR 120 and false positives INR 15. Decision: choose threshold using training out-of-fold probabilities. Consequence: decision rule reflects operational costs and is frozen before test evaluation.
## DR-003 — Support fallback
Context: no paid model API or key is required. Decision: use deterministic, locally runnable retrieval and refusal fallback. Consequence: groundedness and reproducibility take precedence over generative fluency.
## Risk register
| Risk | Impact | Mitigation |
|---|---|---|
| Synthetic-to-real shift | High | Monitor drift and recalibrate |
| City performance gaps | Medium | Report subgroup metrics and human review |
| Prompt injection | Medium | Input and output guardrails |
