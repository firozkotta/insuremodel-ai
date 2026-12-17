import json, unittest
import numpy as np
import pandas as pd
from pathlib import Path
from src.modeling import clean,split,rates,count_deviance,edit_preview,metrics,FEATURES,AUDIT_ONLY,fit_models,predict
ROOT=Path(__file__).resolve().parents[1]
class ModelingTests(unittest.TestCase):
    def test_edit_deviance_exact(self):
        df=pd.DataFrame({"ClaimNb":[0,1,2,0],"Exposure":[.2,.5,1.,.6]})
        p=np.array([.2,.4,.8,.1]);mask=np.array([True,False,True,False]);base=metrics(df,p)
        c={"expected_claims":float((p[mask]*df.Exposure.to_numpy()[mask]).sum()),"observed_claims":int(df.ClaimNb.to_numpy()[mask].sum())}
        for d in [-.4,0,.35]:
            adjusted=p.copy();adjusted[mask]*=np.exp(d)
            exact=metrics(df,adjusted);preview=edit_preview(base,c,d)
            for k in preview:self.assertAlmostEqual(preview[k],exact[k],12)
    def test_poisson_zero(self):
        self.assertAlmostEqual(float(count_deviance([0],[.2])[0]),.4)
    def test_research_features(self):
        self.assertTrue(set(FEATURES).isdisjoint(AUDIT_ONLY))
        self.assertNotIn("Exposure",FEATURES);self.assertNotIn("ClaimNb",FEATURES);self.assertNotIn("IDpol",FEATURES)
    def test_clean_and_split(self):
        n=200
        df=pd.DataFrame({"IDpol":np.arange(n),"ClaimNb":np.arange(n)%8==0,"Exposure":.5,"VehPower":6,
            "VehAge":2,"BonusMalus":70,"VehBrand":"B1","VehGas":"Regular","DrivAge":31,"Region":"R1","Area":"A","Density":10})
        dup=df.iloc[[0]].copy();bad=df.iloc[[1]].copy();bad["IDpol"]=201;bad["Exposure"]=0
        cleaned,q=clean(pd.concat([df,dup,bad],ignore_index=True))
        self.assertEqual(q["invalid_rows"],1);self.assertEqual(q["duplicate_policy_rows"],2)
        a,b,c=split(cleaned);self.assertEqual(len(a)+len(b)+len(c),len(cleaned))
        self.assertTrue(set(a.IDpol).isdisjoint(c.IDpol))
    def test_artifact(self):
        r=json.loads((ROOT/"docs/assets/results.json").read_text())
        self.assertEqual(sum(r["split"][k] for k in ("train","validation","test")),r["dataset"]["valid_rows"])
        self.assertEqual(r["models"][0]["id"],r["validation_champion"])
        self.assertIn(r["review_model"],[x["id"] for x in r["models"]])
        for m in r["models"]:
            self.assertGreater(m["test"]["poisson_deviance"],0)
            self.assertEqual(m["test"]["rows"],r["split"]["test"])
        self.assertNotIn("IDpol",r["model_features"])
        self.assertTrue(all(c["rows"]>=100 and c["exposure_years"]>=40 for rows in r["cohorts"].values() for c in rows))
        for s in ["reference","holdout","stress"]:self.assertAlmostEqual(sum(r["monitoring"][s]),1,10)
        self.assertEqual(r["ebm_enabled"], "ebm" in [m["id"] for m in r["models"]])
if __name__=="__main__":unittest.main()
