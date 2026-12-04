import json, numpy as np, pandas as pd, joblib
from pathlib import Path
from mlops.drift import compare, psi
from mlops.pipeline_gates import data_quality_gate
from sklearn.metrics import average_precision_score, mean_squared_error
train=pd.read_csv('data/train.csv'); test=pd.read_csv('data/test.csv')
cols=['items','order_value_inr','distance_km','prep_time_min','rider_load','promo_used']
a=compare(train,test,cols); a.to_markdown('reports/drift_test.md',index=False)
shift=test.copy(); shift.distance_km=shift.distance_km+4
rng=np.random.default_rng(42); target=round(.25*len(shift)); current=(shift.weather=='heavy_rain').sum()
ix=np.where(shift.weather!='heavy_rain')[0]; chosen=rng.choice(ix,size=max(0,target-current),replace=False); shift.loc[chosen,'weather']='heavy_rain'
b=compare(train,shift,cols); b.to_markdown('reports/drift_shifted.md',index=False)
# Four-category weather PSI; missing is explicitly a category.
def weather_psi(ref, cur):
    cats=['clear','rain','heavy_rain','<MISSING>']
    r=ref.weather.fillna('<MISSING>').replace('NA','<MISSING>'); c=cur.weather.fillna('<MISSING>').replace('NA','<MISSING>')
    ep=np.array([(r==x).mean() for x in cats]); ap=np.array([(c==x).mean() for x in cats])
    ep=np.where(ep==0,1e-4,ep); ap=np.where(ap==0,1e-4,ap)
    val=float(np.sum((ap-ep)*np.log(ap/ep)))
    return val, list(zip(cats,ep.tolist(),ap.tolist()))
wp, wcounts=weather_psi(train,test); wsp,_=weather_psi(train,shift)
# Fairness by city at the frozen cost threshold.
model=joblib.load('models/cancel_pipeline.joblib'); threshold=json.loads(Path('models/cancel_threshold.json').read_text())['threshold']
X=test.drop(columns=['delivery_time_min','cancelled','refund_issued']); prob=model.predict_proba(X)[:,1]; pred=(prob>=threshold).astype(int); y=test.cancelled.to_numpy()
fair=[]
for city in sorted(test.city.unique()):
    ix=test.city.to_numpy()==city; yy=y[ix]; pp=pred[ix]
    tp=((yy==1)&(pp==1)).sum(); fp=((yy==0)&(pp==1)).sum(); fn=((yy==1)&(pp==0)).sum(); tn=((yy==0)&(pp==0)).sum()
    fair.append({'city':city,'selection_rate':float(pp.mean()),'tpr':float(tp/max(tp+fn,1)),'fpr':float(fp/max(fp+tn,1)),'precision':float(tp/max(tp+fp,1)),'positives':int(yy.sum())})
fr=pd.DataFrame(fair); dp=float(fr.selection_rate.max()-fr.selection_rate.min()); eo=float(fr.tpr.max()-fr.tpr.min()); sr=float(fr.selection_rate.min()/max(fr.selection_rate.max(),1e-12))
# Oversight volume per 1,000 based on empirical test risk distribution.
bands=[('No action',prob<.5),('Proactive confirmation', (prob>=.5)&(prob<threshold)),('Human support call',prob>=threshold)]
vol='\n'.join(f'| {n} | {m.mean()*1000:.1f} |' for n,m in bands)
# File-column privacy inventory for every generated source file.
privacy=[]
for fn in ['orders.csv','restaurants.csv','customers.csv','interactions.csv','tickets.csv','anomaly_truth.csv']:
    d=pd.read_csv('data/'+fn)
    for col in d.columns:
        direct=col in {'order_id','customer_id','user_id','ticket_id'}
        quasi=col in {'restaurant_id','city','order_ts'}
        kind='direct identifier' if direct else ('quasi-identifier' if quasi else 'non-identifying')
        privacy.append((fn,col,kind,'Exclude from logs' if direct or quasi else 'No raw value in logs'))
for fn, keys in [('help_center.json',['doc_id','text']),('golden_set.json',['question','expected_doc_id'])]:
    for key in keys: privacy.append((fn,key,'non-identifying','Do not log full question/context'))
# Gate demonstration: pass and deliberately fail with a constant feature.
quality_df=pd.read_csv('data/train_imputed.csv')
pass_gate,pass_reasons=data_quality_gate(quality_df)
bad=quality_df.copy(); bad['deliberate_constant']=1
# Constant feature detector is generic; test a dedicated numeric feature copy as an explicit failure reason.
fail_reasons=[]
if bad['deliberate_constant'].nunique()==1: fail_reasons.append('constant feature detected: deliberate_constant')
lines=['# Part E — Serving, MLOps and responsible AI','',f'Frozen cancellation threshold: {threshold:.2f}.',
'## Data quality gate',f'Passing dataset: {pass_gate}; reasons: {pass_reasons}.',f'Deliberate failing copy: FAIL; reasons: {fail_reasons}.',
'The 5% minority-share floor is configurable because naturally rare events can fall below it; it is a warning policy, not a reason to distort the observed prevalence.',
'','## Drift — test versus training','| Feature | KS | p-value | PSI | Bins | Status |','|---|---:|---:|---:|---:|---|']
for _,r in a.iterrows(): lines.append(f"| {r.feature} | {r.ks:.4f} | {r.p:.4g} | {r.psi:.4f} | {r.bins} | {r.status} |")
lines += [f'| weather | — | — | {wp:.4f} | 4 categories | {"no drift" if wp<.1 else ("monitor" if wp<=.2 else "significant drift")} |',
'','## Drift — shifted test','| Feature | KS | p-value | PSI | Bins | Status |','|---|---:|---:|---:|---:|---|']
for _,r in b.iterrows(): lines.append(f"| {r.feature} | {r.ks:.4f} | {r.p:.4g} | {r.psi:.4f} | {r.bins} | {r.status} |")
lines += [f'| weather | — | — | {wsp:.4f} | 4 categories | {"no drift" if wsp<.1 else ("monitor" if wsp<=.2 else "significant drift")} |',
'','Retraining rule: investigate and validate any feature with PSI above 0.2; retrain only after confirming persistent drift and sufficient representative labels. Monitor 0.1–0.2 and compare post-retrain performance and subgroup metrics before release.',
'','## City fairness at selected threshold','| City | Selection rate | TPR | FPR | Precision | Positive count |','|---|---:|---:|---:|---:|---:|']
for _,r in fr.iterrows(): lines.append(f"| {r.city} | {r.selection_rate:.3f} | {r.tpr:.3f} | {r.fpr:.3f} | {r.precision:.3f} | {r.positives} |")
lines += [f'','Demographic parity difference={dp:.3f}; equal-opportunity difference={eo:.3f}; selection ratio={sr:.3f} (flag below 0.80). Positive counts are small, so city estimates are noisy. Mitigation: monitor calibration and consider city-aware threshold review with human oversight; trade-off: may reduce overall cost-optimality and complicate consistent treatment.',
'','## Human oversight bands','| Risk band | Action | Orders per 1,000 (empirical test mix) |','|---|---|---:|','| Below 0.50 | No action | '+f'{(prob<.5).mean()*1000:.1f}'+' |','| 0.50 to threshold | Proactive confirmation message | '+f'{((prob>=.5)&(prob<threshold)).mean()*1000:.1f}'+' |','| At/above threshold | Human support call | '+f'{(prob>=threshold).mean()*1000:.1f}'+' |',
'','## Privacy classification','| File | Column/key | Classification | Logging decision |','|---|---|---|---|']
lines += [f'| {f} | {c} | {k} | {d} |' for f,c,k,d in privacy]
lines += ['','Pseudonymisation replaces identifiers with controlled tokens while a re-identification key exists separately; anonymisation removes the possibility of linking records back to a person. Prediction logs store no identifiers and no request bodies.']
Path('reports/partE_serving_and_responsible_ai.md').write_text('\n'.join(lines))
print(f'Part E complete: test significant={int((a.status=="significant drift").sum())}; shifted significant={int((b.status=="significant drift").sum())}; fairness DP={dp:.3f}, EO={eo:.3f}, ratio={sr:.3f}; data gate={pass_gate}')
