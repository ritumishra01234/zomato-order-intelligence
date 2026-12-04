
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split
from src.cleaning import clean_orders, flag_outliers, impute_train_test

Path("reports").mkdir(exist_ok=True)
raw = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
log=[]
clean = clean_orders(raw, log)
assert not clean.duplicated().any()
assert set(clean.city.unique()) == {"Bengaluru","Mumbai","Delhi","Hyderabad","Pune"}
assert (clean["items"] >= 1).all() and (clean.distance_km.dropna() > 0).all()
assert clean.order_ts.notna().all()
assert clean.order_ts.between(pd.Timestamp("2026-01-01"),pd.Timestamp("2026-04-30 23:59")).all()
assert pd.api.types.is_numeric_dtype(clean.order_value_inr)
train,test=train_test_split(clean,test_size=.2,random_state=42,stratify=clean.cancelled)
train=train.copy(); test=test.copy()
train,test,fences=flag_outliers(train,test)
train.to_csv("data/train.csv",index=False); test.to_csv("data/test.csv",index=False)
ti,tei,medians=impute_train_test(train,test)
assert ti.isna().sum().sum()==0 and tei.isna().sum().sum()==0
ti.to_csv("data/train_imputed.csv",index=False); tei.to_csv("data/test_imputed.csv",index=False)
# Auditable join checks and descriptive tables.
rest=pd.read_csv("data/restaurants.csv"); cust=pd.read_csv("data/customers.csv").drop(columns=["city"])
merged=ti.merge(rest,on="restaurant_id",how="left",indicator="_merge_restaurant").merge(
    cust,on="customer_id",how="left",indicator="_merge_customer")
assert (merged._merge_restaurant=="both").all() and (merged._merge_customer=="both").all()
grp=merged.groupby(["city","weather"],observed=True).agg(
    mean_eta=("delivery_time_min","mean"),orders=("order_id","count"),cancel_rate=("cancelled","mean")).reset_index()
city_pct=(merged.assign(over60=merged.delivery_time_min>60).groupby("city").over60.mean()*100)
cities=sorted(merged.city.unique()); weathers=["clear","rain","heavy_rain"]
arr=merged.delivery_time_min.to_numpy(); ca=merged.city.to_numpy(); wa=merged.weather.to_numpy()
np_pct={c:float(np.mean(arr[ca==c]>60)*100) for c in cities}
np_mat=np.array([[np.nanmean(arr[(ca==c)&(wa==w)]) for w in weathers] for c in cities])
pd_mat=merged.pivot_table(index="city",columns="weather",values="delivery_time_min",aggfunc="mean").reindex(index=cities,columns=weathers).to_numpy()
assert max(abs(np_pct[c]-city_pct[c]) for c in cities)<1e-6
assert np.nanmax(abs(np_mat-pd_mat))<1e-6
# Train-only EDA and tests.
eda=ti.copy()
skew=[]
for col in ["delivery_time_min","order_value_inr"]:
    skew.append((col,eda[col].skew(),np.log1p(eda[col].clip(lower=0)).skew()))
corr=eda.select_dtypes("number").corr()["delivery_time_min"].drop("delivery_time_min").abs().sort_values(ascending=False).head(3)
clear=eda.loc[eda.weather=="clear","delivery_time_min"].sample(500,random_state=42)
rain=eda.loc[eda.weather=="rain","delivery_time_min"].sample(500,random_state=42)
sh1=stats.shapiro(clear); sh2=stats.shapiro(rain)
normal=(sh1.pvalue>=.05 and sh2.pvalue>=.05)
test1=stats.ttest_ind(clear,rain,equal_var=False) if normal else stats.mannwhitneyu(clear,rain,alternative="two-sided")
city_groups=[g.delivery_time_min.values for _,g in eda.groupby("city")]
test2=stats.f_oneway(*city_groups) if normal else stats.kruskal(*city_groups)
ct=pd.crosstab(eda.payment_mode,eda.cancelled); chi=stats.chi2_contingency(ct)
mean=eda.delivery_time_min.mean(); sd=eda.delivery_time_min.std(); n=len(eda)
ci=(mean-1.96*sd/np.sqrt(n),mean+1.96*sd/np.sqrt(n))
lines=["# Part A — Data foundation and statistical audit","",
"## Cleaning log","| Stage | Rows | Missing cells (distance, prep, load, weather) |","|---|---:|---:|"]
lines += [f"| {s} | {r} | {m} |" for s,r,m in log]
lines += [f"| Training IQR outlier flags | {int(train.is_value_outlier.sum())} / {len(train)} | fences INR {fences[0]:.2f}–{fences[1]:.2f} |",
          f"| Test IQR outlier flags | {int(test.is_value_outlier.sum())} / {len(test)} | train-only fences |",
          f"| Imputation | {len(ti)} train / {len(tei)} test | 0 / 0 |",
          "",f"Cleaned rows: **{len(clean)}**. Split: {len(train)} train, {len(test)} test. Train-only medians: `{medians}`.",
          "", "## Merge and NumPy equivalence",f"Maximum city-percentage difference: {max(abs(np_pct[c]-city_pct[c]) for c in cities):.3g}; matrix maximum absolute difference: {np.nanmax(abs(np_mat-pd_mat)):.3g}.",
          "", "## City-weather summary",grp.to_markdown(index=False),"","## Percentage above 60 minutes by city",city_pct.rename("percent").to_frame().to_markdown(),
          "", "## EDA", "| Feature | Raw skew | Log1p skew |","|---|---:|---:|"]
lines += [f"| {c} | {a:.4f} | {b:.4f} |" for c,a,b in skew]
lines += ["","Top absolute numeric correlations with ETA:","| Feature | Absolute correlation |","|---|---:|"]+[f"| {k} | {v:.4f} |" for k,v in corr.items()]
lines += ["","## Hypothesis tests",f"Shapiro clear p={sh1.pvalue:.5g}; rain p={sh2.pvalue:.5g}; selected {'Welch t-test' if normal else 'Mann–Whitney U'}.",
f"Weather comparison statistic={test1.statistic:.4f}, p={test1.pvalue:.5g}; H0 equal distributions/means, H1 differ; alpha=.05; {'evidence of difference' if test1.pvalue<.05 else 'insufficient evidence of difference'}.",
f"City comparison statistic={test2.statistic:.4f}, p={test2.pvalue:.5g}; H0 all city distributions equal, H1 at least one differs; alpha=.05; {'evidence of city variation' if test2.pvalue<.05 else 'insufficient evidence of city variation'}.",
"Payment mode × cancellation observed:","",ct.to_markdown(),"","Expected frequencies:","",pd.DataFrame(chi.expected_freq,index=ct.index,columns=ct.columns).to_markdown(),
f"Chi-square={chi.statistic:.4f}, p={chi.pvalue:.5g}; H0 independent, H1 associated; alpha=.05; {'association detected' if chi.pvalue<.05 else 'no association detected'}. Association is not causation because confounding and selection may explain it.",
f"95% CI for mean ETA: [{ci[0]:.3f}, {ci[1]:.3f}] minutes (x̄ ± 1.96s/√n). In repeated samples, 95% of intervals constructed this way would contain the population mean.",
"Type I error: conclude weather groups differ when they do not; Type II error: miss a real difference.",
"","## Data quality register","| Dimension | Defect and affected rows | Cleaning step |","|---|---|---|",
"| Accuracy | 25 zero-item rows and 15 negative-distance rows | Step 4 |",
"| Completeness | Missing numeric cells plus 240 weather text-NA values | Steps 2 and train-only imputation |",
"| Consistency | Two timestamp formats, city variants and INR strings | Steps 2–3 |",
"| Timeliness | Timestamp window checked; see assertions and source counts | Validation |"]
Path("reports/partA_data_audit.md").write_text("\n".join(lines))
print(f"Part A complete: {len(clean)} cleaned rows; train={len(train)} test={len(test)}; NumPy max diff={np.nanmax(abs(np_mat-pd_mat)):.3g}")
