# Model card — ETA
- Intended use: order-time delivery estimate in minutes; decision support, not a guarantee.
- Training data: synthetic orders generated with seed 2026; stratified Part A train split.
- Metrics: populated by `scripts/partB_eta.py` in `reports/partB_eta_model.md`.
- Limitations: synthetic process, city/weather mix and missingness may not represent real operations; estimates can be less reliable for long-distance and heavy-rain orders.
- Ethical considerations: communicate uncertainty and monitor segment error; do not use as a punitive rider-performance measure.
