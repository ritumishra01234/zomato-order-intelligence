# Model card — cancellation risk
- Intended use: prioritise proactive confirmation; never automatically penalise a customer or restaurant.
- Training data: synthetic orders; positive class is `cancelled=1`.
- Metrics: see `reports/partB_cancel_risk.md`.
- Limitations: rare-event uncertainty, synthetic feature relationships and threshold sensitivity.
- Ethical considerations: evaluate city-level selection and error rates; retain human review for consequential interventions.
