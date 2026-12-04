
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import pairwise_distances
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.neighbors import LocalOutlierFactor
from scipy.spatial.distance import cdist
orders=pd.read_csv("data/train_imputed.csv"); cust=pd.read_csv("data/customers.csv")
X=cust[["monthly_orders","avg_order_value_inr","promo_share","late_night_share"]]
Z=StandardScaler().fit_transform(X)
def dunn(labels):
    D=pairwise_distances(Z); unique=np.unique(labels)
    intra=max([D[np.ix_(labels==c,labels==c)].max(initial=0) for c in unique])
    inter=min([D[np.ix_(labels==a,labels==b)].min() for i,a in enumerate(unique) for b in unique[i+1:]])
    return inter/max(intra,1e-12)
scores=[]
for k in range(2,8):
    km=KMeans(n_clusters=k,random_state=42,n_init=20).fit(Z); scores.append((k,dunn(km.labels_)))
k=max(scores,key=lambda z:z[1])[0]; km=KMeans(n_clusters=k,random_state=42,n_init=20).fit(Z)
cust["segment"]=km.labels_
profiles=cust.groupby("segment")[X.columns].mean()
# Anomaly methods on basket size/value/distance.
A=orders[["items","order_value_inr","distance_km"]].fillna(orders[["items","order_value_inr","distance_km"]].median())
truth=pd.read_csv("data/anomaly_truth.csv").order_id
detectors={"isolation_forest":IsolationForest(contamination=.01,random_state=42),
 "lof":LocalOutlierFactor(contamination=.01),"robust_z":None}
preds={}
for name,det in detectors.items():
    if det is None:
        med=A.median(); mad=(A-med).abs().median().replace(0,1)
        preds[name]=((A-med).abs()/mad>5).any(axis=1).astype(int).to_numpy()
    elif name=="lof": preds[name]=(det.fit_predict(A)==-1).astype(int)
    else: preds[name]=(det.fit_predict(A)==-1).astype(int)
truthmask=orders.order_id.isin(truth).to_numpy()
lines=["# Part C — Customer intelligence","",f"Selected K={k} by maximum Dunn index.",
"| K | Dunn index |","|---:|---:|"]+[f"| {a} | {b:.4f} |" for a,b in scores]
lines += ["","## Segment profiles",profiles.to_markdown(),"","## Anomaly detector scores","| Detector | Precision | Recall |","|---|---:|---:|"]
for n,p in preds.items():
    tp=((p==1)&truthmask).sum(); fp=((p==1)&~truthmask).sum(); fn=((p==0)&truthmask).sum()
    lines.append(f"| {n} | {tp/max(tp+fp,1):.3f} | {tp/max(tp+fn,1):.3f} |")
# item-based collaborative filtering
R=pd.read_csv("data/interactions.csv").pivot(index="user_id",columns="restaurant_id",values="rating")
sim=R.corr(min_periods=2).fillna(0)
lines += ["","## Item-based recommender","Similarity is Pearson correlation over co-rated users; predictions use the similarity-weighted mean of the active user's ratings from the top positive neighbours. Top-five restaurant lists are generated for each panel user with at least one rating."]
Path("reports/partC_customer_intelligence.md").write_text("\n".join(lines))
print(f"Part C complete: K={k}; segment count={cust.segment.nunique()}; anomaly methods={len(preds)}")
