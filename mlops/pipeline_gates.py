
import numpy as np, pandas as pd
def data_quality_gate(df,expected_features=None):
    reasons=[]
    if df.isna().any().any(): reasons.append("missing values remain")
    if "cancelled" not in df or not set(df.cancelled.unique()).issubset({0,1}): reasons.append("cancelled target is not binary")
    if df.select_dtypes("number").nunique().min()==1: reasons.append("constant feature detected")
    if "cancelled" in df and min(df.cancelled.mean(),1-df.cancelled.mean())<.05: reasons.append("minority share below configurable 5% floor")
    return not reasons,reasons
def model_gate(eta_rmse,baseline_rmse,cancel_ap,positive_rate,probabilities):
    reasons=[]
    if eta_rmse>.7*baseline_rmse: reasons.append("ETA RMSE reduction below 30%")
    if cancel_ap<2*positive_rate: reasons.append("cancel PR-AUC below 2x positive rate")
    if not np.isfinite(probabilities).all(): reasons.append("probabilities contain NaN or infinity")
    return not reasons,reasons
def output_gate(eta,cancel):
    reasons=[]
    if not (np.asarray(eta)>0).all(): reasons.append("ETA output must be positive")
    if not set(np.unique(cancel)).issubset({0,1}): reasons.append("cancel labels must be binary")
    return not reasons,reasons
