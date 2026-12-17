"""Portfolio loss analysis and interventional SHAP on original feature groups."""
import hashlib
from math import comb
from pathlib import Path
from urllib.request import urlopen
import numpy as np
import pandas as pd
from sklearn.linear_model import GammaRegressor
from sklearn.metrics import mean_gamma_deviance
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from .modeling import FEATURES, LABELS, SEED, binned, predict, rates
from sklearn.ensemble import HistGradientBoostingRegressor

def severity_data(cache):
    path = Path(cache) / "freMTPL2sev.arff"
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        with urlopen("https://www.openml.org/s3/datasets/0004/41215/dataset_41215.arff", timeout=90) as response:
            data = response.read()
    else:
        data = path.read_bytes()
    if hashlib.md5(data, usedforsecurity=False).hexdigest() != "24cc74449e3931cb1aad0d43a12e7a6e":
        raise ValueError("Unexpected OpenML 41215 checksum. Verify the release before training.")
    path.write_bytes(data)
    return pd.read_csv(path,skiprows=4,names=["IDpol","ClaimAmount"])

def reconcile(policies, claims):
    if not policies.IDpol.is_unique or not np.isfinite(claims.values).all() or (claims.ClaimAmount<=0).any():
        raise ValueError("Check policy keys and positive claim amounts")
    grouped = claims.groupby("IDpol").ClaimAmount.agg(["size","sum"])
    linked = policies.join(grouped,on="IDpol").fillna({"size":0,"sum":0})
    keep = linked.ClaimNb.eq(linked["size"])
    return linked[keep], {"source_claims":len(claims),"unmatched_claims":int((~claims.IDpol.isin(policies.IDpol)).sum()),
        "mismatched_policies":int((~keep).sum()), "eligible_policies":int(keep.sum()),
        "eligible_claims":int(linked.loc[keep,"size"].sum())}

def loss_analysis(parts,claims):
    linked, counts = reconcile(pd.concat(parts),claims)
    train,val,test = [linked.loc[linked.index.isin(s.index)] for s in parts]
    def claim_rows(part):
        return claims.merge(part[["IDpol"]+FEATURES],on="IDpol",validate="many_to_one")
    tr,va,te = map(claim_rows,(train,val,test))
    severity=make_pipeline(OneHotEncoder(handle_unknown="ignore"), GammaRegressor(alpha=.05,max_iter=500))
    severity.fit(binned(tr),tr.ClaimAmount)
    def estimates(frame):
        return {"Mean severity":np.full(len(frame),tr.ClaimAmount.mean()),"Gamma GLM":severity.predict(binned(frame))}
    def scores(rows):
        return {name:{"gamma_deviance":float(mean_gamma_deviance(rows.ClaimAmount,p)),
                      "mae":float(np.abs(p-rows.ClaimAmount).mean()),"predicted_mean":float(p.mean())}
                for name,p in estimates(rows).items()}
    validation=scores(va)
    chosen=min(validation,key=lambda k:validation[k]["gamma_deviance"])
    frequency=make_pipeline(OneHotEncoder(handle_unknown="ignore",sparse_output=False),
        HistGradientBoostingRegressor(loss="poisson",random_state=SEED,min_samples_leaf=150,max_leaf_nodes=20,
                                      max_iter=100,learning_rate=.06,early_stopping=False))
    frequency.fit(binned(train), rates(train),histgradientboostingregressor__sample_weight=train.Exposure)
    expected_count=frequency.predict(binned(test))*test.Exposure.to_numpy()
    estimated={name:float(p@expected_count) for name,p in estimates(test).items()}
    observed=float(test["sum"].sum())
    return {**counts,"source":"OpenML 41215 v1","units":"source monetary units",
        "split_claims":[len(tr),len(va),len(te)],"split_policies":[len(train),len(val),len(test)],
        "validation":validation,"test":scores(te),"selected":chosen,"expected":estimated,"observed":observed,
        "exposure":float(test.Exposure.sum()),"expected_claims":float(expected_count.sum()),
        "observed_mean":float(te.ClaimAmount.mean()),"largest_claim_share":float(te.ClaimAmount.max()/observed),
        "relative_error":estimated[chosen]/observed-1}

def shapley(values,n):
    """Exact Shapley sum over all coalitions of n features, one vector per coalition."""
    return np.column_stack([sum((values[s | (1<<i)]-values[s])/(n*comb(n-1,s.bit_count()))
        for s in range(1<<n) if not s & (1<<i)) for i in range(n)])

def explanations(models,train,test):
    sample=test.sample(256,random_state=SEED)[FEATURES].reset_index(drop=True)
    bg=train.sample(32,random_state=SEED+1)[FEATURES].reset_index(drop=True)
    subset={k:models[k] for k in ("boost","glm","gam")}
    vals={k:[] for k in subset}
    x=sample.loc[sample.index.repeat(len(bg))].reset_index(drop=True)
    background=pd.concat([bg]*len(sample),ignore_index=True)
    for mask in range(1<<len(FEATURES)):
        hybrid=background.copy()
        for i,f in enumerate(FEATURES):
            if mask & (1<<i): hybrid[f]=x[f]
        for k,p in predict(subset,hybrid).items():
            vals[k].append(p.reshape(len(sample),len(bg)).mean(axis=1))
    result={}
    for k,v in vals.items():
        phi=shapley(v,len(FEATURES))
        err=float(np.max(np.abs(v[0]+phi.sum(axis=1)-v[-1])))
        if err>1e-8: raise ValueError("SHAP additivity check failed")
        result[k]={"max_residual":err,"importance":dict(zip(map(LABELS.get,FEATURES),np.abs(phi).mean(axis=0).tolist()))}
    return {"sample":len(sample),"background":len(bg),"models":result}
