# Zomato Order Intelligence Platform

A reproducible synthetic end-to-end order intelligence capstone: data cleaning, ETA regression, cancellation-risk prediction, customer intelligence, policy support retrieval, FastAPI serving and MLOps checks. This is a fictional exercise; it contains no real Zomato data or policy.

## Environment
Python 3.11 is pinned in the Docker base. Create a virtual environment and install `requirements.txt`. The guaranteed support fallback is deterministic TF-IDF retrieval and extractive policy responses; it does not require an API key. The neural challenger uses CPU PyTorch. Chroma persistence and local Hugging Face models are optional extensions; the included local index stores TF-IDF vectors for an offline path. Docker is provided but must be built and verified on your machine.

## Data dictionary

| File | Columns and meaning |
|---|---|
| `orders.csv` (raw, deliberately dirty) | `order_id` identifier; `customer_id` joins to customers; `restaurant_id` joins to restaurants; `order_ts` in two formats; `city` with inconsistent case, spaces and Bangalore spelling; `items`; `order_value_inr` INR basket value, sometimes text; `distance_km`; `prep_time_min`; `rider_load`; `weather`; `payment_mode`; `promo_used`; `delivery_time_min` ETA target; `cancelled` cancellation target; `refund_issued` post-outcome field. |
| `restaurants.csv` | `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier` (1–3). |
| `customers.csv` | `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`. |
| `interactions.csv` | `user_id`, `restaurant_id`, `rating` (1–5); separate panel, not customer IDs. |
| `tickets.csv` | `ticket_id`, `text`, `category` (six support categories). |
| `anomaly_truth.csv` | `order_id` values for 120 injected abnormal baskets; use only for Part C scoring. |
| `help_center.json`, `golden_set.json` | 18 policy documents and 16 retrieval evaluation questions with expected document IDs. |

## Required repository layout
`src/` holds reusable cleaning and feature code; `scripts/` contains reproducible Part A–E entry points; `reports/` holds Markdown results; `models/` holds fitted artefacts; `app/` the API; `guardrails/` input/output safety; `mlops/` gates, monitoring and drift; `docs/` model cards, decisions and verification evidence.

## Reproduction commands
Run from repository root in this order. Each script prints a completion line and writes its report/artifact.
```bash
python data/generate_data.py
PYTHONPATH=. python scripts/partA_clean_and_audit.py
PYTHONPATH=. python scripts/partB_eta.py
PYTHONPATH=. python scripts/partB_cancel.py
PYTHONPATH=. python scripts/partB_neural.py
PYTHONPATH=. python scripts/partC_intelligence.py
PYTHONPATH=. python scripts/partD_build_index.py
PYTHONPATH=. python scripts/partD_support.py
PYTHONPATH=. python scripts/partE_checks.py
PYTHONPATH=. python tests/api_checks.py
```

## API
After training, start with `uvicorn app.main:app --host 0.0.0.0 --port 8000`. `/health`, `/predict/eta`, `/predict/cancel` and `/support/ask` are exposed. Requests are schema-validated; model files are trusted local artefacts only. The prediction log excludes request bodies and identifiers.

## Reproducibility and integrity
Seeds are fixed at 42 in analysis/model scripts; the supplied data generator uses its required seed 2026. Test data is held out for final reporting. Never load joblib or pickle files from untrusted sources. Replace report placeholders only with values produced by your own run. Commit your own meaningful development history to `main`; this archive does not fabricate GitHub commits.

## Important implementation note
This is a runnable baseline for the full pipeline, with real generated data, trained model artefacts, reports, API, and verification evidence. The fine-grained rubric items not yet implemented are listed explicitly in `docs/IMPLEMENTATION_NOTES.md`; do not represent those items as completed until the additional analyses and tests have been added and rerun.
