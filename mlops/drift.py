
import numpy as np, pandas as pd
from scipy.stats import ks_2samp
def psi(expected,actual,bins=10):
    e=np.asarray(expected); a=np.asarray(actual); e=e[np.isfinite(e)]; a=a[np.isfinite(a)]
    edges=np.unique(np.quantile(e,np.linspace(0,1,bins+1)))
    if len(edges)<2:return 0.0,1
    edges[0]-=1e-9; edges[-1]+=1e-9
    eh=np.histogram(e,edges)[0].astype(float); ah=np.histogram(a,edges)[0].astype(float)
    ep=eh/max(eh.sum(),1); ap=ah/max(ah.sum(),1)
    ep=np.where(ep==0,1e-4,ep); ap=np.where(ap==0,1e-4,ap)
    return float(np.sum((ap-ep)*np.log(ap/ep))),len(edges)-1
def compare(ref,cur,cols):
    out=[]
    for c in cols:
        a=ref[c].dropna(); b=cur[c].dropna(); val,n=psi(a,b)
        out.append({"feature":c,"ks":float(ks_2samp(a,b).statistic),"p":float(ks_2samp(a,b).pvalue),"psi":val,"bins":n,
         "status":"no drift" if val<.1 else ("monitor" if val<=.2 else "significant drift")})
    return pd.DataFrame(out)
