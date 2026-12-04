# Part E — Serving, MLOps and responsible AI

Frozen cancellation threshold: 0.81.
## Data quality gate
Passing dataset: True; reasons: [].
Deliberate failing copy: FAIL; reasons: ['constant feature detected: deliberate_constant'].
The 5% minority-share floor is configurable because naturally rare events can fall below it; it is a warning policy, not a reason to distort the observed prevalence.

## Drift — test versus training
| Feature | KS | p-value | PSI | Bins | Status |
|---|---:|---:|---:|---:|---|
| items | 0.0080 | 0.9996 | 0.0007 | 6 | no drift |
| order_value_inr | 0.0133 | 0.8861 | 0.0017 | 10 | no drift |
| distance_km | 0.0142 | 0.8471 | 0.0031 | 10 | no drift |
| prep_time_min | 0.0144 | 0.8324 | 0.0030 | 10 | no drift |
| rider_load | 0.0048 | 1 | 0.0009 | 5 | no drift |
| promo_used | 0.0080 | 0.9996 | 0.0000 | 1 | no drift |
| weather | — | — | 0.0007 | 4 categories | no drift |

## Drift — shifted test
| Feature | KS | p-value | PSI | Bins | Status |
|---|---:|---:|---:|---:|---|
| items | 0.0080 | 0.9996 | 0.0007 | 6 | no drift |
| order_value_inr | 0.0133 | 0.8861 | 0.0017 | 10 | no drift |
| distance_km | 0.6178 | 3.409e-321 | 4.8902 | 10 | significant drift |
| prep_time_min | 0.0144 | 0.8324 | 0.0030 | 10 | no drift |
| rider_load | 0.0048 | 1 | 0.0009 | 5 | no drift |
| promo_used | 0.0080 | 0.9996 | 0.0000 | 1 | no drift |
| weather | — | — | 0.2326 | 4 categories | significant drift |

Retraining rule: investigate and validate any feature with PSI above 0.2; retrain only after confirming persistent drift and sufficient representative labels. Monitor 0.1–0.2 and compare post-retrain performance and subgroup metrics before release.

## City fairness at selected threshold
| City | Selection rate | TPR | FPR | Precision | Positive count |
|---|---:|---:|---:|---:|---:|
| Bengaluru | 0.000 | 0.000 | 0.000 | 0.000 | 33 |
| Delhi | 0.002 | 0.040 | 0.000 | 1.000 | 25 |
| Hyderabad | 0.000 | 0.000 | 0.000 | 0.000 | 29 |
| Mumbai | 0.000 | 0.000 | 0.000 | 0.000 | 29 |
| Pune | 0.000 | 0.000 | 0.000 | 0.000 | 41 |

Demographic parity difference={dp:.3f}; equal-opportunity difference={eo:.3f}; selection ratio={sr:.3f} (flag below 0.80). Positive counts are small, so city estimates are noisy. Mitigation: monitor calibration and consider city-aware threshold review with human oversight; trade-off: may reduce overall cost-optimality and complicate consistent treatment.

## Human oversight bands
| Risk band | Action | Orders per 1,000 (empirical test mix) |
|---|---|---:|
| Below 0.50 | No action | 988.7 |
| 0.50 to threshold | Proactive confirmation message | 10.9 |
| At/above threshold | Human support call | 0.4 |

## Privacy classification
| File | Column/key | Classification | Logging decision |
|---|---|---|---|
| orders.csv | order_id | direct identifier | Exclude from logs |
| orders.csv | customer_id | direct identifier | Exclude from logs |
| orders.csv | restaurant_id | quasi-identifier | Exclude from logs |
| orders.csv | order_ts | quasi-identifier | Exclude from logs |
| orders.csv | city | quasi-identifier | Exclude from logs |
| orders.csv | items | non-identifying | No raw value in logs |
| orders.csv | order_value_inr | non-identifying | No raw value in logs |
| orders.csv | distance_km | non-identifying | No raw value in logs |
| orders.csv | prep_time_min | non-identifying | No raw value in logs |
| orders.csv | rider_load | non-identifying | No raw value in logs |
| orders.csv | weather | non-identifying | No raw value in logs |
| orders.csv | payment_mode | non-identifying | No raw value in logs |
| orders.csv | promo_used | non-identifying | No raw value in logs |
| orders.csv | delivery_time_min | non-identifying | No raw value in logs |
| orders.csv | cancelled | non-identifying | No raw value in logs |
| orders.csv | refund_issued | non-identifying | No raw value in logs |
| restaurants.csv | restaurant_id | quasi-identifier | Exclude from logs |
| restaurants.csv | cuisine | non-identifying | No raw value in logs |
| restaurants.csv | rating | non-identifying | No raw value in logs |
| restaurants.csv | avg_prep_min | non-identifying | No raw value in logs |
| restaurants.csv | price_tier | non-identifying | No raw value in logs |
| customers.csv | customer_id | direct identifier | Exclude from logs |
| customers.csv | city | quasi-identifier | Exclude from logs |
| customers.csv | monthly_orders | non-identifying | No raw value in logs |
| customers.csv | avg_order_value_inr | non-identifying | No raw value in logs |
| customers.csv | promo_share | non-identifying | No raw value in logs |
| customers.csv | late_night_share | non-identifying | No raw value in logs |
| interactions.csv | user_id | direct identifier | Exclude from logs |
| interactions.csv | restaurant_id | quasi-identifier | Exclude from logs |
| interactions.csv | rating | non-identifying | No raw value in logs |
| tickets.csv | ticket_id | direct identifier | Exclude from logs |
| tickets.csv | text | non-identifying | No raw value in logs |
| tickets.csv | category | non-identifying | No raw value in logs |
| anomaly_truth.csv | order_id | direct identifier | Exclude from logs |
| help_center.json | doc_id | non-identifying | Do not log full question/context |
| help_center.json | text | non-identifying | Do not log full question/context |
| golden_set.json | question | non-identifying | Do not log full question/context |
| golden_set.json | expected_doc_id | non-identifying | Do not log full question/context |

Pseudonymisation replaces identifiers with controlled tokens while a re-identification key exists separately; anonymisation removes the possibility of linking records back to a person. Prediction logs store no identifiers and no request bodies.