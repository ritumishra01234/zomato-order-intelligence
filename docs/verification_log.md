# Verification log
Run from repository root. Paste actual outputs from your machine after each command; do not replace them with illustrative values.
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
Docker verification, when Docker is available:
```bash
docker build -t order-intelligence .
docker run --rm -p 8000:8000 order-intelligence
curl http://localhost:8000/health
```

## Local execution evidence (this build)
The following commands were executed successfully in the provided Python runtime:

```text
python data/generate_data.py
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16

PYTHONPATH=. python scripts/partA_clean_and_audit.py
Part A complete: 11960 cleaned rows; train=9568 test=2392; NumPy max diff=1.42e-14

PYTHONPATH=. python scripts/partB_eta.py
ETA complete: baseline RMSE=14.750, final RMSE=5.372, model bytes=7781900

PYTHONPATH=. python scripts/partB_cancel.py
Cancellation complete: selected=logistic, threshold=0.81, test PR-AUC=0.357, cost/1000=7826.1

PYTHONPATH=. python scripts/partB_neural.py
Neural challenger complete: epochs=13, test PR-AUC=0.3029, ROC-AUC=0.8030

PYTHONPATH=. python scripts/partC_intelligence.py
Part C complete: K=3; segment count=3; anomaly methods=3

PYTHONPATH=. python scripts/partD_build_index.py
Index built: 18 docs; embedding dimension=201; longest policy=130; longest indexed=142

PYTHONPATH=. python scripts/partD_support.py
Part D complete: documents=18, golden=16, Hit@3=0.750, MRR=0.622

PYTHONPATH=. python scripts/partE_checks.py
Part E complete: test significant=0; shifted significant=1; fairness DP=0.002, EO=0.040, ratio=0.000; data gate=True

PYTHONPATH=. python tests/api_checks.py
API checks passed: valid endpoints, 1e-9 offline parity, invalid 422, injection refused.
```

Docker was not built or run in this environment. The API tests exercise the local FastAPI application. This log records the actual run outputs above; run again after any local changes.
