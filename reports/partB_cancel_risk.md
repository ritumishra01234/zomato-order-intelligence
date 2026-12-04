# Part B — Cancellation risk
Positive rate train=0.0654; test=0.0656. Dummy never-cancel accuracy=0.9344; no-skill PR-AUC=0.0656.
Best CV approach=logistic, OOF PR-AUC=0.2715; test PR-AUC=0.3569, ROC-AUC=0.8102.
Cost threshold=0.81; test cost INR/1,000=7826.09; precision=1.000; recall=0.006; F1=0.013; confusion matrix=[[2235, 0], [156, 1]].
At 0.5: cost INR/1,000=6973.24; precision=0.704; recall=0.121; F1=0.207; confusion matrix=[[2227, 8], [138, 19]].
Accuracy can look high by predicting the majority class; ROC-AUC can obscure precision at a low base rate. PR-AUC focuses on positive-class retrieval and is therefore the preferred headline metric.
Leakage demonstration is intentionally excluded from the deployable model: refund_issued and delivery_time_min are unavailable at order time and encode outcome information.
Cost = INR 120 per false negative + INR 15 per false positive; threshold selected from training OOF probabilities only.

## CV comparison
| Approach | OOF PR-AUC | ROC-AUC |
|---|---:|---:|
| logistic | 0.2715 | 0.7907 |
| weighted | 0.2667 | 0.7887 |
| random_forest | 0.2343 | 0.7695 |
| smote_logistic | 0.2662 | 0.7872 |