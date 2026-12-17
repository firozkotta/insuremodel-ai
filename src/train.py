"""Train on public OpenML freMTPL2freq and export aggregate-only benchmark artifact."""
from __future__ import annotations
import argparse,hashlib,json,platform,os
from importlib.metadata import version
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.datasets import fetch_openml
from .modeling import *
from .analysis import severity_data, loss_analysis, explanations

NAMES={"constant":"Portfolio mean","glm":"Poisson GLM","gam":"Additive binned GAM","boost":"Gradient boosted trees","ebm":"Explainable Boosting Machine"}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--csv",type=Path,help="Previously downloaded OpenML dataset 41214 (same columns)")
    ap.add_argument("--out",type=Path,default=Path("docs/assets/results.json"))
    ap.add_argument("--cache-dir",type=Path,default=Path("data/cache"))
    ap.add_argument("--no-ebm",action="store_true",help="Explicitly skip optional EBM; artifact records omission")
    args=ap.parse_args()
    if args.csv:
        raw=pd.read_csv(args.csv); source_id="user-supplied CSV (expected OpenML 41214)"
        input_sha=hashlib.sha256(args.csv.read_bytes()).hexdigest()
    else:
        raw=fetch_openml(data_id=41214,as_frame=True,parser="auto",data_home=str(args.cache_dir)).frame
        source_id="OpenML dataset 41214, freMTPL2freq v1";input_sha=None
    df,quality=clean(raw)
    # Canonical row-content digest with fixed order; avoids dependence on CSV byte serialization.
    dataset_hash=hashlib.sha256(pd.util.hash_pandas_object(df,index=False).values.tobytes()).hexdigest()
    train,val,test=split(df)
    print("Rows",quality,"splits",len(train),len(val),len(test),flush=True)
    models=fit_models(train,use_ebm=not args.no_ebm)
    print("Trained",list(models),flush=True)
    pv=predict(models,val);pt=predict(models,test);ptr=predict(models,train)
    comparisons=[{"id":k,"name":NAMES[k],"validation":metrics(val,pv[k]),"test":metrics(test,pt[k])} for k in models]
    comparisons.sort(key=lambda x:x["validation"]["poisson_deviance"])
    ref_model="gam"; test_rate=pt[ref_model]; val_rate=pv[ref_model]
    age=pd.cut(test.DrivAge,[-np.inf,25,35,45,55,65,75,np.inf],
            labels=["18–25","26–35","36–45","46–55","56–65","66–75","76+"]).astype(str)
    extras={}
    if not args.csv:
        extras["loss"]=loss_analysis((train,val,test),severity_data(args.cache_dir))
        extras["shap"]=explanations(models,train,test)
    now=datetime.now(timezone.utc).isoformat()
    run_id=f'freq-{dataset_hash[:10]}-{datetime.fromisoformat(now).strftime("%Y%m%dT%H%M%SZ")}'
    report={**extras,
        "schema_version":1,"run_id":run_id,"generated_at":now,
        "dataset":{"name":"French motor third-party liability frequency","source":source_id,
            "openml_id":41214,"url":"https://www.openml.org/d/41214","attribution":"Dutang and Charpentier, CASdatasets",
            "input_sha256":input_sha,"canonical_row_hash":dataset_hash,**quality},
        "environment":{"python":platform.python_version(),"scikit_learn":sklearn.__version__,"numpy":np.__version__,"interpret_core":version("interpret-core") if not args.no_ebm else None,"git_commit":os.environ.get("GITHUB_SHA")},
        "split":{"seed":SEED,"train":len(train),"validation":len(val),"test":len(test),
            "method":"60/20/20 seeded policy-disjoint, claim-presence-stratified; no dates available for temporal backtesting"},
        "model_features":FEATURES,"audit_only_features":AUDIT_ONLY,
        "models":comparisons,"validation_champion":comparisons[0]["id"],"review_model":ref_model,
        "review_base":metrics(val,val_rate),"review_terms":review_terms(models[ref_model],val,val_rate),
        "calibration":calibration(test,test_rate),
        "cohorts":{"Driver age (audit only)":grouped(test,test_rate,age),"Region (audit only)":grouped(test,test_rate,test.Region),
            "Vehicle age":grouped(test,test_rate,binned(test).VehAge)},
        "monitoring":monitoring(train,ptr[ref_model],test,test_rate),
        "limits":["Historical French motor frequency benchmark; not US claim data and not Chubb data.",
            "Not a pricing, underwriting, claims adjudication or consumer decision system.",
            "Loss estimates, when available, cover only reconciled policies and may be selection-biased.",
            "Group calibration is diagnostic, not a finding of legal fairness. Sparse groups are suppressed.",
            "Random holdout is not a temporal or external validation. Stress reweighting is simulated.",
            "An editable additive GAM is retained for review even if another model has better validation deviance.",
            "Published outputs are aggregates only. No individual policy records or model training data are exported.",
            "Interactive edits are validation previews, not trained or deployed model changes."],
        "model_selection":"Select best validation Poisson deviance for benchmark ranking; distinct reviewable additive model for review. Test metrics reported only after fitting.",
        "ebm_enabled":not args.no_ebm,
    }
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    for m in comparisons:print(m["name"],"validation",round(m["validation"]["poisson_deviance"],6),"test",round(m["test"]["poisson_deviance"],6))
    print("Aggregate report:",args.out,flush=True)

if __name__=="__main__":main()
