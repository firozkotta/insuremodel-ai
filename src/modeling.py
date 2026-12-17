"""Reproducible exposure-weighted frequency models and aggregate evaluation."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import PoissonRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split

SEED = 42
NUMERIC = ["VehPower", "VehAge", "BonusMalus"]
CATEGORICAL = ["VehBrand", "VehGas"]
FEATURES = NUMERIC + CATEGORICAL
AUDIT_ONLY = ["DrivAge", "Region", "Area", "Density"]
LABELS = {"VehPower":"Vehicle power", "VehAge":"Vehicle age", "BonusMalus":"Prior bonus/malus", "VehBrand":"Vehicle brand", "VehGas":"Fuel type"}
BINS = {
    "VehPower": [-np.inf, 5, 7, 9, 11, np.inf],
    "VehAge": [-np.inf, 2, 5, 10, 15, 25, np.inf],
    "BonusMalus": [-np.inf, 50, 70, 90, 100, 125, 150, np.inf],
}
BIN_NAMES = {
    "VehPower": ["≤5","6–7","8–9","10–11","12+"],
    "VehAge": ["0–2","3–5","6–10","11–15","16–25","26+"],
    "BonusMalus": ["50","51–70","71–90","91–100","101–125","126–150","151+"],
}

def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    required = ["IDpol","ClaimNb","Exposure"] + FEATURES + AUDIT_ONLY
    absent = set(required) - set(raw.columns)
    if absent: raise ValueError(f"Missing columns: {sorted(absent)}")
    df = raw[required].copy()
    for f in ["IDpol","ClaimNb","Exposure"] + NUMERIC + ["DrivAge","Density"]:
        df[f] = pd.to_numeric(df[f],errors="coerce")
    for f in CATEGORICAL+["Region","Area"]:
        df[f] = df[f].astype("string")
    valid = df.notna().all(axis=1)
    valid &= np.isfinite(df[["IDpol","ClaimNb","Exposure"]+NUMERIC+["DrivAge","Density"]]).all(axis=1)
    valid &= (df.Exposure>0)&(df.ClaimNb>=0)&(df.ClaimNb%1==0)
    valid &= (df.VehPower>=0)&(df.VehAge>=0)&(df.BonusMalus>=50)&(df.DrivAge>=18)&(df.Density>=0)
    df = df.loc[valid].copy()
    duplicate = df.IDpol.duplicated(keep=False)
    # Exclude all records for duplicated policy IDs to prevent leakage.
    duplicates = int(duplicate.sum())
    removed = int((~valid).sum())
    df = df.loc[~duplicate].reset_index(drop=True)
    for c in CATEGORICAL+["Region","Area"]: df[c]=df[c].astype(str)
    return df, {"raw_rows":len(raw),"valid_rows":len(df),"invalid_rows":removed,"duplicate_policy_rows":duplicates,
                "claim_count":int(df.ClaimNb.sum()),"exposure_years":float(df.Exposure.sum()),
                "nonzero_claim_policies":int((df.ClaimNb>0).sum())}

def split(df, seed=SEED):
    train, hold = train_test_split(df,test_size=.4,random_state=seed,stratify=df.ClaimNb>0)
    validation,test=train_test_split(hold,test_size=.5,random_state=seed+1,stratify=hold.ClaimNb>0)
    assert not(set(train.IDpol)&set(validation.IDpol) or set(train.IDpol)&set(test.IDpol) or set(validation.IDpol)&set(test.IDpol))
    return train, validation, test

def rates(df): return df.ClaimNb.to_numpy(dtype=float)/df.Exposure.to_numpy(dtype=float)

def binned(df):
    out=pd.DataFrame(index=df.index)
    for f in NUMERIC: out[f]=pd.cut(df[f],BINS[f],labels=BIN_NAMES[f],include_lowest=True).astype(str)
    for f in CATEGORICAL: out[f]=df[f].astype(str)
    return out[FEATURES]

def fit_models(train, use_ebm=True):
    x = train[FEATURES]
    y = rates(train); w=train.Exposure.to_numpy()
    avg=float(np.average(y,weights=w))
    linear=Pipeline([("features", ColumnTransformer([("numeric",StandardScaler(),NUMERIC),
                  ("category",OneHotEncoder(handle_unknown="ignore",sparse_output=False),CATEGORICAL)])),
                  ("model",PoissonRegressor(alpha=1e-4,max_iter=300))])
    linear.fit(x,y,model__sample_weight=w)
    gam=Pipeline([("bins",OneHotEncoder(handle_unknown="ignore",sparse_output=False)),
                  ("model",PoissonRegressor(alpha=1e-4,max_iter=400))])
    gam.fit(binned(train),y,model__sample_weight=w)
    boost=Pipeline([("features",ColumnTransformer([("numeric","passthrough",NUMERIC),
                  ("category",OneHotEncoder(handle_unknown="ignore",sparse_output=False),CATEGORICAL)])),
                 ("model",HistGradientBoostingRegressor(loss="poisson",max_iter=100,learning_rate=.06,max_leaf_nodes=20,
                         min_samples_leaf=150,random_state=SEED))])
    boost.fit(x,y,model__sample_weight=w)
    models={"constant":avg,"glm":linear,"gam":gam,"boost":boost}
    if use_ebm:
        from interpret.glassbox import ExplainableBoostingRegressor
        ebm=ExplainableBoostingRegressor(objective="poisson_deviance",interactions=0,max_bins=64,
            outer_bags=4,learning_rate=.05,max_rounds=200,early_stopping_rounds=30,
            min_samples_leaf=50,n_jobs=2,random_state=SEED)
        ebm.fit(x,y,sample_weight=w)
        models["ebm"]=ebm
    return models

def predict(models,df):
    pred={}
    for k,m in models.items():
        if k=="constant": p=np.full(len(df),m)
        elif k=="gam": p=m.predict(binned(df))
        else: p=m.predict(df[FEATURES])
        pred[k]=np.clip(np.asarray(p,dtype=float),1e-10,None)
    return pred

def count_deviance(count, mu):
    count=np.asarray(count,dtype=float); mu=np.clip(np.asarray(mu,dtype=float),1e-10,None)
    logterm=np.zeros_like(count)
    positive=count>0
    logterm[positive]=count[positive]*np.log(count[positive]/mu[positive])
    return 2*(logterm-count+mu)

def metrics(df,pred):
    count=df.ClaimNb.to_numpy(dtype=float); exp=df.Exposure.to_numpy(dtype=float)
    mu=pred*exp
    return {"poisson_deviance":float(count_deviance(count,mu).sum()/exp.sum()),
            "weighted_mae":float(np.sum(np.abs(count-mu))/exp.sum()),"actual_rate":float(count.sum()/exp.sum()),
            "predicted_rate":float(mu.sum()/exp.sum()),"observed_expected":float(count.sum()/mu.sum()),
            "expected_claims":float(mu.sum()),"actual_claims":int(count.sum()),
            "exposure_years":float(exp.sum()),"rows":len(df)}

def grouped(df,pred,groups,min_rows=100,min_exposure=40):
    g=pd.DataFrame({"group":np.asarray(groups,dtype=str),"count":df.ClaimNb.to_numpy(),
                    "exposure":df.Exposure.to_numpy(),"pred":pred*df.Exposure.to_numpy()})
    result=[]
    for label, sub in g.groupby("group",sort=True):
        n=len(sub); e=float(sub.exposure.sum()); c=int(sub["count"].sum()); mu=float(sub.pred.sum())
        if n<min_rows or e<min_exposure: continue
        result.append({"group":label,"rows":n,"exposure_years":e,"claims":c,"expected_claims":mu,
                       "actual_rate":c/e,"predicted_rate":mu/e,"observed_expected":c/mu,
                       "low_claim_count":bool(c<30)})
    return result

def calibration(df,pred):
    rank=pd.Series(pred).rank(method="first").to_numpy()
    buckets=np.minimum(10, 1+np.floor((rank-1)*10/len(rank))).astype(int)
    return sorted(grouped(df,pred,[f"Decile {b}" for b in buckets]),key=lambda x:int(x["group"].split()[-1]))

def review_terms(model,validation,pred):
    enc=model.named_steps["bins"]; coef=model.named_steps["model"].coef_
    z=binned(validation); w=validation.Exposure.to_numpy(); y=validation.ClaimNb.to_numpy(); mu=pred*w
    terms=[]; j=0
    for f,cats in zip(FEATURES, enc.categories_):
        cats=list(cats); co=coef[j:j+len(cats)]; j+=len(cats)
        bin_w=np.array([w[z[f].to_numpy()==c].sum() for c in cats])
        center=float(np.average(co,weights=bin_w)) if bin_w.sum()>0 else 0
        records=[]
        for c,score in zip(cats,co):
            mask=z[f].to_numpy()==c
            if mask.sum()<100 or w[mask].sum()<40: continue
            records.append({"bin":str(c),"rate_factor":float(np.exp(score-center)), "rows":int(mask.sum()),
                "exposure_years":float(w[mask].sum()),"observed_claims":int(y[mask].sum()),
                "expected_claims":float(mu[mask].sum()),
                "deviance_sum":float(count_deviance(y[mask],mu[mask]).sum())})
        if f in BIN_NAMES: records.sort(key=lambda a:BIN_NAMES[f].index(a["bin"]))
        terms.append({"feature":f,"label":LABELS[f],"bins":records})
    return terms

def edit_preview(base,cell,delta):
    """Exact aggregate validation impact of one additive log-rate adjustment."""
    shift=float(np.exp(delta)); change=cell["expected_claims"]*(shift-1)
    new_expected=base["expected_claims"]+change
    new_dev=base["poisson_deviance"]+2*(change-cell["observed_claims"]*delta)/base["exposure_years"]
    return {"poisson_deviance":float(new_dev),"expected_claims":float(new_expected),
            "predicted_rate":float(new_expected/base["exposure_years"]),
            "observed_expected":float(base["actual_claims"]/new_expected)}

def monitoring(reference,p_ref,holdout,p_hold):
    # Fixed reference risk-score bands. Compare exposure-weighted shares; stress is simulated.
    q=np.unique(np.quantile(p_ref,[.2,.4,.6,.8]))
    edges=np.r_[-np.inf,q,np.inf]
    def shares(x,weights):
        n=np.histogram(x,bins=edges,weights=weights)[0]; return n/n.sum()
    a=shares(p_ref,reference.Exposure.to_numpy())
    b=shares(p_hold,holdout.Exposure.to_numpy())
    stress_weights=holdout.Exposure.to_numpy()*np.where(holdout.VehAge.to_numpy()>15,3.,1.)
    c=shares(p_hold,stress_weights)
    def psi(z):
        aa=np.maximum(a,1e-8); zz=np.maximum(z,1e-8)
        return float(np.sum((zz-aa)*np.log(zz/aa)))
    return {"method":"Exposure-weighted score-band PSI; non-temporal holdout and simulated older-vehicle mix",
            "reference":a.tolist(),"holdout":b.tolist(),"stress":c.tolist(),
            "holdout_psi":psi(b),"stress_psi":psi(c),"bands":[f"Band {i+1}" for i in range(len(a))]}
