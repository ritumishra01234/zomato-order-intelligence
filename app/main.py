
from pathlib import Path
import time, json, joblib, pandas as pd, numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Literal
from guardrails.input_guard import check_input
from guardrails.output_guard import sanitize
from mlops.monitoring import metrics
app=FastAPI(title="Order Intelligence API",version="1.0.0")
eta_model=None; cancel_model=None; threshold=.5
class OrderInput(BaseModel):
    order_id:int|None=None
    customer_id:int
    restaurant_id:int
    order_ts:str
    city:str
    items:int=Field(ge=1)
    order_value_inr:float=Field(gt=0)
    distance_km:float=Field(gt=0)
    prep_time_min:float=Field(gt=0)
    rider_load:int=Field(ge=0)
    weather:Literal["clear","rain","heavy_rain"]
    payment_mode:str
    promo_used:int=Field(ge=0,le=1)
@app.on_event("startup")
def load_models():
    global eta_model,cancel_model,threshold
    if Path("models/eta_pipeline.joblib").exists(): eta_model=joblib.load("models/eta_pipeline.joblib")
    if Path("models/cancel_pipeline.joblib").exists(): cancel_model=joblib.load("models/cancel_pipeline.joblib")
    p=Path("models/cancel_threshold.json")
    if p.exists(): threshold=json.loads(p.read_text())["threshold"]
@app.get("/health")
def health(): return {"status":"ok","eta_loaded":eta_model is not None,"cancel_loaded":cancel_model is not None}
def row(x): return pd.DataFrame([x.model_dump(exclude_none=True)])
@app.post("/predict/eta")
def predict_eta(x:OrderInput):
    t=time.perf_counter()
    if eta_model is None: return {"eta_minutes":0.0,"model_available":False}
    val=float(eta_model.predict(row(x))[0]); lat=(time.perf_counter()-t)*1000
    metrics.record(lat)
    Path("logs").mkdir(exist_ok=True)
    with open("logs/predictions.jsonl","a") as f:f.write(json.dumps({"timestamp":time.time(),"model_version":"1.0","endpoint":"eta","prediction":val,"confidence":None,"latency_ms":lat})+"\n")
    return {"eta_minutes":val,"model_available":True}
@app.post("/predict/cancel")
def predict_cancel(x:OrderInput):
    t=time.perf_counter()
    if cancel_model is None:return {"cancel_probability":0.0,"cancel_flag":False,"model_available":False}
    prob=float(cancel_model.predict_proba(row(x))[:,1][0]); flag=prob>=threshold; lat=(time.perf_counter()-t)*1000
    metrics.record(lat,flagged=flag)
    Path("logs").mkdir(exist_ok=True)
    with open("logs/predictions.jsonl","a") as f:f.write(json.dumps({"timestamp":time.time(),"model_version":"1.0","endpoint":"cancel","prediction":int(flag),"confidence":prob,"latency_ms":lat})+"\n")
    return {"cancel_probability":prob,"cancel_flag":bool(flag),"threshold":threshold,"model_available":True}
class SupportInput(BaseModel): question:str=Field(min_length=1,max_length=2000)
@app.post("/support/ask")
def support_ask(x:SupportInput):
    if check_input(x.question)["blocked"]:return {"answer":"I don't have information about that. Please contact support.","refused":True}
    try:
        from scripts_support_runtime import answer
        a,ref=answer(x.question)
    except Exception:
        a="I don't have information about that. Please contact support."; ref=True
    return {"answer":sanitize(a),"refused":ref}
