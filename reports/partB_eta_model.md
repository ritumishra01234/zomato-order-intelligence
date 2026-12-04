# Part B — ETA regression

Baseline test RMSE (train mean): 14.7496 minutes.
Final RF test RMSE: 5.3722; reduction: 63.6%; 30% target: met.
Validation RMSE: 5.2658; test MAE: 3.9206; R²: 0.8673.
Artifact SHA-256: `2dcb983123a18af5447367acd812ce1178d3cd8f57554a6e2d2e18629bc49d4b`; size: 7,781,900 bytes.
Leakage register: order_id identifier; customer_id excluded from feature vector; city reserved for segment audit; order_ts transformed into hour features; delivery_time_min is target; cancelled is separate target; refund_issued is post-outcome leakage. prep_time_min and rider_load are included as operational inputs only if available when ETA is displayed; this implementation includes both.

## Candidate test metrics (reporting only)
| Model | RMSE | MAE | R² |
|---|---:|---:|---:|
| linear | 4.929 | 3.540 | 0.888 |
| ridge | 4.929 | 3.540 | 0.888 |
| lasso | 5.986 | 4.488 | 0.835 |
| elastic | 7.353 | 5.608 | 0.751 |
| random_forest | 5.372 | 3.921 | 0.867 |

## KNN validation sweep
| k | CV RMSE |
|---:|---:|
| 3 | 7.748 |
| 5 | 7.372 |
| 7 | 7.220 |
| 9 | 7.173 |
| 11 | 7.145 |
| 13 | 7.157 |
| 15 | 7.155 |
| 17 | 7.163 |
| 19 | 7.164 |
| 21 | 7.181 |
| 23 | 7.202 |
| 25 | 7.239 |
| 27 | 7.269 |
| 29 | 7.297 |
| 31 | 7.324 |

The saved artefact is loaded only from a trusted repository; never load untrusted pickle/joblib files.