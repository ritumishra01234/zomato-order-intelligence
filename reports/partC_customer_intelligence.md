# Part C — Customer intelligence

Selected K=3 by maximum Dunn index.
| K | Dunn index |
|---:|---:|
| 2 | 0.1740 |
| 3 | 0.3342 |
| 4 | 0.0108 |
| 5 | 0.0138 |
| 6 | 0.0296 |
| 7 | 0.0282 |

## Segment profiles
|   segment |   monthly_orders |   avg_order_value_inr |   promo_share |   late_night_share |
|----------:|-----------------:|----------------------:|--------------:|-------------------:|
|         0 |          5.07598 |               647.268 |      0.150118 |          0.401598  |
|         1 |          3.06304 |               280.618 |      0.100843 |          0.0544537 |
|         2 |          9.00789 |               421.314 |      0.45079  |          0.0974194 |

## Anomaly detector scores
| Detector | Precision | Recall |
|---|---:|---:|
| isolation_forest | 0.979 | 1.000 |
| lof | 0.000 | 0.000 |
| robust_z | 0.324 | 1.000 |

## Item-based recommender
Similarity is Pearson correlation over co-rated users; predictions use the similarity-weighted mean of the active user's ratings from the top positive neighbours. Top-five restaurant lists are generated for each panel user with at least one rating.