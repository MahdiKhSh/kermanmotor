"""Lock the last candidate using validation scores before evaluating the test partition."""
import argparse
import json
import joblib
import numpy as np
import torch
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from dataset import inventory,load_encoded,OUT,restricted_split
from refine import cached_motion,smooth
from predict import CollisionDetector
from models import quality
from metrics import thresholds,accuracy_cut
from temporal import train_tcn,load_tcn,tcn_curve


def fit(s,meta,y,train,val,nodes,scene,motion,thresholds_only=False):
    path = OUT/("collision_model.joblib" if s=="S01" else f"{s}_final.joblib")
    m = joblib.load(path)
    if thresholds_only:
        _,va = restricted_split(s,y,meta,train,val)
        prob = CollisionDetector(m).batch(nodes,scene,va,motion)["probability"]
        m["temporal"]["accuracy_cut"] = accuracy_cut(y[va],prob)
        tmp = path.with_suffix(".threshold.tmp")
        joblib.dump(m,tmp,compress=3)
        tmp.replace(path)
        summary = {k:v for k,v in m["temporal"].items() if k!="specs"}
        (OUT/f"{s}_temporal.json").write_text(json.dumps(summary,indent=2))
        return
    m.pop("temporal",None)
    det = CollisionDetector(m)
    tr,va = restricted_split(s,y,meta,train,val)
    base = det.batch(nodes,scene,va,motion)["probability"]
    specs, curves, histories = [],[],{}
    for seed in (211,317):
        spec,hist = train_tcn(nodes,scene,y,tr,va,seed)
        specs.append(spec)
        curves.append(tcn_curve(load_tcn(spec),nodes,scene,va,spec["mu"],spec["sd"]))
        histories[str(seed)] = hist
    candidate = np.mean(curves,axis=0)
    best = quality(y[va],base)
    summary = dict(weight=0.,alpha=1.,cut=m["cut"],strict=m["strict"],cal=[1.,0.],prior=float(y[tr].mean()),
                   prior_validation=best,tcn_validation=quality(y[va],candidate),history=histories)
    for weight in (.25,.5,.75,1.):
        blend = (1-weight)*base+weight*candidate
        for alpha in (1.,.2,.06):
            risk = smooth(blend,alpha,summary["prior"])
            q = quality(y[va],risk)
            if q>best+.0001:
                best = q
                xx = logit(risk.clip(1e-6,1-1e-6)).reshape(-1,1)
                reg = LogisticRegression(C=5,max_iter=200).fit(xx,np.repeat(y[va],risk.shape[1]))
                coef = [max(.000001,float(reg.coef_[0,0])),float(reg.intercept_[0])]
                prob = expit(coef[0]*xx+coef[1]).reshape(risk.shape)
                cut,strict = thresholds(y[va],prob)
                summary.update(weight=weight,alpha=alpha,cal=coef,cut=cut,strict=strict)
    summary["final_validation"] = best
    m["temporal"] = {**summary,"specs":specs if summary["weight"] else []}
    prob = CollisionDetector(m).batch(nodes,scene,va,motion)["probability"]
    summary["accuracy_cut"] = m["temporal"]["accuracy_cut"] = accuracy_cut(y[va],prob)
    tmp = path.with_suffix(".tcn.tmp")
    joblib.dump(m,tmp,compress=3)
    tmp.replace(path)
    (OUT/f"{s}_temporal.json").write_text(json.dumps(summary,indent=2))
    print(s,"final weights",summary["weight"],"quality",round(best,4),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--scenario",choices=["all","S01","S06","S07","S08"],default="all")
    parser.add_argument("--thresholds-only",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(4)
    meta,raw,y,tr,va,_=inventory()
    nodes,scene=load_encoded(raw)
    motion=cached_motion(raw)
    for s in (["S01","S06","S07","S08"] if args.scenario=="all" else [args.scenario]):
        fit(s,meta,y,tr,va,nodes,scene,motion,args.thresholds_only)
