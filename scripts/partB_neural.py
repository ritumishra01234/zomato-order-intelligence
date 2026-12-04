
import json, numpy as np, pandas as pd, torch
from pathlib import Path
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from src.features import build_features
torch.manual_seed(42); np.random.seed(42)
train=pd.read_csv("data/train_imputed.csv"); test=pd.read_csv("data/test_imputed.csv")
freq=train.restaurant_id.value_counts().to_dict()
X=build_features(train.drop(columns=["delivery_time_min","cancelled","refund_issued"]),freq)
Xt=build_features(test.drop(columns=["delivery_time_min","cancelled","refund_issued"]),freq)
X=pd.get_dummies(X,dummy_na=False).fillna(0); Xt=pd.get_dummies(Xt,dummy_na=False).reindex(columns=X.columns,fill_value=0).fillna(0)
sc=StandardScaler(); a=sc.fit_transform(X).astype("float32"); b=sc.transform(Xt).astype("float32")
y=train.cancelled.to_numpy().astype("float32"); yt=test.cancelled.to_numpy()
idx,vid=train_test_split(np.arange(len(y)),test_size=.2,random_state=42,stratify=y)
model=torch.nn.Sequential(torch.nn.Linear(a.shape[1],64),torch.nn.BatchNorm1d(64),torch.nn.ReLU(),
 torch.nn.Linear(64,32),torch.nn.BatchNorm1d(32),torch.nn.ReLU(),torch.nn.Linear(32,1))
pos=max(1,float((y==1).sum())); neg=float((y==0).sum())
loss=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg/pos]))
opt=torch.optim.Adam(model.parameters(),lr=.001); sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=3)
best=float("inf"); patience=0
for epoch in range(80):
    model.train()
    for batch in np.array_split(np.random.permutation(idx),max(1,len(idx)//128)):
        xb=torch.tensor(a[batch]); yb=torch.tensor(y[batch]).reshape(-1,1)
        opt.zero_grad(); l=loss(model(xb),yb); l.backward(); opt.step()
    model.eval()
    with torch.no_grad(): vl=loss(model(torch.tensor(a[vid])),torch.tensor(y[vid]).reshape(-1,1)).item()
    sched.step(vl)
    if vl<best: best=vl; patience=0; torch.save(model.state_dict(),"models/cancel_mlp.pt")
    else: patience+=1
    if patience>=10: break
model.load_state_dict(torch.load("models/cancel_mlp.pt",map_location="cpu",weights_only=True)); model.eval()
with torch.no_grad(): prob=torch.sigmoid(model(torch.tensor(b))).numpy().ravel()
ap=average_precision_score(yt,prob); roc=roc_auc_score(yt,prob)
report=f"""# Part B — Neural challenger

CPU PyTorch MLP: 64/32 hidden units, batch normalisation, ReLU, weighted BCE, Adam, ReduceLROnPlateau and early stopping. Validation only was used for epoch selection.

Test PR-AUC: {ap:.4f}; ROC-AUC: {roc:.4f}. Compare these with the selected Stage 2 model; the neural challenger is not automatically promoted.
"""
Path("reports/partB_neural_challenger.md").write_text(report)
print(f"Neural challenger complete: epochs={epoch+1}, test PR-AUC={ap:.4f}, ROC-AUC={roc:.4f}")
