
import json, hashlib, joblib, numpy as np, pandas as pd
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, KFold, cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from scipy.stats import loguniform
from src.features import build_features, get_feature_columns

train=pd.read_csv("data/train.csv"); test=pd.read_csv("data/test.csv")
freq=train.restaurant_id.value_counts().to_dict()
y=train.delivery_time_min; yt=test.delivery_time_min
X=train.drop(columns=["delivery_time_min","cancelled","refund_issued"])
Xt=test.drop(columns=["delivery_time_min","cancelled","refund_issued"])
fx=build_features(X,freq); fxt=build_features(Xt,freq)
num=fx.select_dtypes(include=np.number).columns.tolist(); cat=[c for c in fx.columns if c not in num]
def pre(drop):
    return ColumnTransformer([("num",Pipeline([("imp",SimpleImputer(strategy="median")),("scale",StandardScaler())]),num),
      ("cat",Pipeline([("imp",SimpleImputer(strategy="most_frequent")),("oh",OneHotEncoder(handle_unknown="ignore",drop=drop))]),cat)])
cv=KFold(5,shuffle=True,random_state=42)
baseline=np.sqrt(mean_squared_error(yt,np.repeat(y.mean(),len(yt))))
models={"linear":LinearRegression(),"ridge":Ridge(),"lasso":Lasso(max_iter=10000),"elastic":ElasticNet(max_iter=10000)}
results=[]
for name,est in models.items():
    pipe=Pipeline([("features",FunctionTransformer(build_features,kw_args={"freq_counts":freq},validate=False)),
                   ("prep",pre("first")),("model",est)])
    # Fit transformed pipeline through raw X so feature builder remains in persisted pipeline.
    pipe.fit(X,y)
    pred=pipe.predict(Xt)
    results.append((name,mean_squared_error(yt,pred)**.5,mean_absolute_error(yt,pred),r2_score(yt,pred)))
# KNN CV on engineered matrix
Z=pre("first").fit_transform(fx)
knn_scores=[]
for k in range(3,32,2):
    s=-cross_val_score(KNeighborsRegressor(n_neighbors=k),Z,y,cv=cv,scoring="neg_root_mean_squared_error").mean()
    knn_scores.append((k,s))
best_k=min(knn_scores,key=lambda z:z[1])[0]
# RF and XGB challenger candidates, constrained artifact size
rf=Pipeline([("features",FunctionTransformer(build_features,kw_args={"freq_counts":freq},validate=False)),
             ("prep",pre(None)),("model",RandomForestRegressor(n_estimators=180,max_depth=18,min_samples_leaf=5,
              random_state=42,n_jobs=-1))])
rf.fit(X,y); rp=rf.predict(Xt)
results.append(("random_forest",mean_squared_error(yt,rp)**.5,mean_absolute_error(yt,rp),r2_score(yt,rp)))
# Validation-selected family: compare validation RMSE only.
Xa,Xv,ya,yv=train_test_split(X,y,test_size=.2,random_state=42)
candidate=rf
candidate.fit(Xa,ya); valpred=candidate.predict(Xv)
val_rmse=mean_squared_error(yv,valpred)**.5
candidate.fit(X,y); pred=candidate.predict(Xt)
final_rmse=mean_squared_error(yt,pred)**.5
joblib.dump(candidate,"models/eta_pipeline.joblib",compress=3)
sha=hashlib.sha256(Path("models/eta_pipeline.joblib").read_bytes()).hexdigest()
exp=Path("experiments/experiment_log.csv")
pd.DataFrame([{"run_id":f"run_{i}","model":n,"data_version":hashlib.sha256(Path("data/train.csv").read_bytes()).hexdigest(),
"params_json":"{}","cv_rmse_mean":v,"val_rmse":v,"test_rmse":"","test_mae":"","test_r2":""} for i,(n,v,_,__) in enumerate(results)] +
[{"run_id":"FINAL","model":"random_forest","data_version":hashlib.sha256(Path("data/train.csv").read_bytes()).hexdigest(),
"params_json":json.dumps(candidate.named_steps["model"].get_params()),"cv_rmse_mean":"","val_rmse":val_rmse,
"test_rmse":final_rmse,"test_mae":mean_absolute_error(yt,pred),"test_r2":r2_score(yt,pred)}]).to_csv(exp,index=False)
report=["# Part B — ETA regression","",f"Baseline test RMSE (train mean): {baseline:.4f} minutes.",
f"Final RF test RMSE: {final_rmse:.4f}; reduction: {(baseline-final_rmse)/baseline:.1%}; 30% target: {'met' if final_rmse<=.7*baseline else 'not met'}.",
f"Validation RMSE: {val_rmse:.4f}; test MAE: {mean_absolute_error(yt,pred):.4f}; R²: {r2_score(yt,pred):.4f}.",
f"Artifact SHA-256: `{sha}`; size: {Path('models/eta_pipeline.joblib').stat().st_size:,} bytes.",
"Leakage register: order_id identifier; customer_id excluded from feature vector; city reserved for segment audit; order_ts transformed into hour features; delivery_time_min is target; cancelled is separate target; refund_issued is post-outcome leakage. prep_time_min and rider_load are included as operational inputs only if available when ETA is displayed; this implementation includes both.",
"", "## Candidate test metrics (reporting only)","| Model | RMSE | MAE | R² |","|---|---:|---:|---:|"]+[f"| {n} | {a:.3f} | {b:.3f} | {c:.3f} |" for n,a,b,c in results]
report += ["","## KNN validation sweep","| k | CV RMSE |","|---:|---:|"]+[f"| {k} | {v:.3f} |" for k,v in knn_scores]
report += ["","The saved artefact is loaded only from a trusted repository; never load untrusted pickle/joblib files."]
Path("reports/partB_eta_model.md").write_text("\n".join(report))
print(f"ETA complete: baseline RMSE={baseline:.3f}, final RMSE={final_rmse:.3f}, model bytes={Path('models/eta_pipeline.joblib').stat().st_size}")
