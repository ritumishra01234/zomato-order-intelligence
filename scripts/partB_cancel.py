
import json, joblib, numpy as np, pandas as pd
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (precision_recall_curve, average_precision_score, roc_auc_score,
 precision_score, recall_score, f1_score, confusion_matrix, accuracy_score)
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from src.features import build_features
from scipy.special import expit
train=pd.read_csv("data/train.csv"); test=pd.read_csv("data/test.csv")
freq=train.restaurant_id.value_counts().to_dict()
y=train.cancelled.astype(int); yt=test.cancelled.astype(int)
X=train.drop(columns=["delivery_time_min","cancelled","refund_issued"])
Xt=test.drop(columns=["delivery_time_min","cancelled","refund_issued"])
fx=build_features(X,freq); num=fx.select_dtypes("number").columns.tolist(); cat=[c for c in fx if c not in num]
prep=ColumnTransformer([("n",Pipeline([("i",SimpleImputer(strategy="median")),("s",StandardScaler())]),num),
 ("c",Pipeline([("i",SimpleImputer(strategy="most_frequent")),("o",OneHotEncoder(handle_unknown="ignore"))]),cat)])
def pipe(est): return Pipeline([("features",FunctionTransformer(build_features,kw_args={"freq_counts":freq},validate=False)),("prep",prep),("model",est)])
cv=StratifiedKFold(5,shuffle=True,random_state=42)
estimators={"logistic":LogisticRegression(max_iter=2000),"weighted":LogisticRegression(class_weight="balanced",max_iter=2000),
 "random_forest":RandomForestClassifier(n_estimators=250,min_samples_leaf=5,class_weight="balanced",random_state=42,n_jobs=-1)}
rows=[]
for name,est in estimators.items():
    p=pipe(est); oof=cross_val_predict(p,X,y,cv=cv,method="predict_proba")[:,1]
    rows.append((name,average_precision_score(y,oof),roc_auc_score(y,oof)))
# SMOTE must be inside each training fold.
smote=ImbPipeline([("features",FunctionTransformer(build_features,kw_args={"freq_counts":freq},validate=False)),
 ("prep",prep),("smote",SMOTE(random_state=42)),("model",LogisticRegression(max_iter=2000))])
oof_s=cross_val_predict(smote,X,y,cv=cv,method="predict_proba")[:,1]
rows.append(("smote_logistic",average_precision_score(y,oof_s),roc_auc_score(y,oof_s)))
best_name,best_ap,_=max(rows,key=lambda z:z[1])
best=pipe(RandomForestClassifier(n_estimators=250,min_samples_leaf=5,class_weight="balanced",random_state=42,n_jobs=-1))
if best_name=="logistic": best=pipe(LogisticRegression(max_iter=2000))
elif best_name=="weighted": best=pipe(LogisticRegression(class_weight="balanced",max_iter=2000))
best_oof=cross_val_predict(best,X,y,cv=cv,method="predict_proba")[:,1]
ths=np.arange(.05,.951,.01)
costs=[(120*((best_oof>=t)&(y.to_numpy()==0)).sum()+15*((best_oof<t)&(y.to_numpy()==1)).sum())/len(y)*1000 for t in ths]
threshold=float(ths[int(np.argmin(costs))])
best.fit(X,y); prob=best.predict_proba(Xt)[:,1]
Path("models").mkdir(exist_ok=True)
joblib.dump(best,"models/cancel_pipeline.joblib",compress=3)
Path("models/cancel_threshold.json").write_text(json.dumps({"threshold":threshold,"cost_per_1000_oof":float(min(costs))},indent=2))
def metrics(t):
    pr=(prob>=t).astype(int); cm=confusion_matrix(yt,pr)
    tp,fp,fn,tn=cm[1,1],cm[0,1],cm[1,0],cm[0,0]
    return cm,precision_score(yt,pr,zero_division=0),recall_score(yt,pr,zero_division=0),f1_score(yt,pr,zero_division=0),(120*fn+15*fp)/len(yt)*1000
cm,p,r,f,c=metrics(threshold); cm5,p5,r5,f5,c5=metrics(.5)
ap=average_precision_score(yt,prob); roc=roc_auc_score(yt,prob)
report=["# Part B — Cancellation risk",f"Positive rate train={y.mean():.4f}; test={yt.mean():.4f}. Dummy never-cancel accuracy={1-yt.mean():.4f}; no-skill PR-AUC={yt.mean():.4f}.",
f"Best CV approach={best_name}, OOF PR-AUC={best_ap:.4f}; test PR-AUC={ap:.4f}, ROC-AUC={roc:.4f}.",
f"Cost threshold={threshold:.2f}; test cost INR/1,000={c:.2f}; precision={p:.3f}; recall={r:.3f}; F1={f:.3f}; confusion matrix={cm.tolist()}.",
f"At 0.5: cost INR/1,000={c5:.2f}; precision={p5:.3f}; recall={r5:.3f}; F1={f5:.3f}; confusion matrix={cm5.tolist()}.",
"Accuracy can look high by predicting the majority class; ROC-AUC can obscure precision at a low base rate. PR-AUC focuses on positive-class retrieval and is therefore the preferred headline metric.",
"Leakage demonstration is intentionally excluded from the deployable model: refund_issued and delivery_time_min are unavailable at order time and encode outcome information.",
"Cost = INR 120 per false negative + INR 15 per false positive; threshold selected from training OOF probabilities only."]
report += ["","## CV comparison","| Approach | OOF PR-AUC | ROC-AUC |","|---|---:|---:|"]+[f"| {n} | {a:.4f} | {b:.4f} |" for n,a,b in rows]
Path("reports/partB_cancel_risk.md").write_text("\n".join(report))
print(f"Cancellation complete: selected={best_name}, threshold={threshold:.2f}, test PR-AUC={ap:.3f}, cost/1000={c:.1f}")
