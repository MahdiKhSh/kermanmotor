"""Validation-only comparison of additional motion features and causal risk smoothing."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.signal import lfilter
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from dataset import inventory, load_encoded, OUT, DATA, restricted_split
from features import PRE
from motion import motion_descriptor
from models import Predictor, quality, tab_curve, THREADS, fit_net, net_curve, unpack_net
from metrics import thresholds
from supervision import participant_targets


def smooth(p, alpha, prior):
    if alpha == 1:
        return p
    initial = np.full((len(p),1),(1-alpha)*prior,dtype='float64')
    return lfilter([alpha],[1.,alpha-1.],p,axis=1,zi=initial)[0]


def motion_features(raw):
    d = motion_descriptor(raw[0])
    values = np.empty((len(raw),*d.shape),np.float32)
    values[0] = d
    for i in range(1,len(raw)):
        values[i] = motion_descriptor(raw[i])
    return values


def cached_motion(raw):
    cache = DATA/"encoded"
    cache.mkdir(exist_ok=True)
    identity = hashlib.sha256(Path(__file__).with_name("motion.py").read_bytes())
    identity.update(Path(__file__).with_name("features.py").read_bytes())
    identity.update(memoryview(np.ascontiguousarray(raw)).cast("B"))
    token = identity.hexdigest()[:12]
    dest = cache/f"motion-{token}.npy"
    if not dest.exists():
        tmp = dest.with_suffix(".tmp")
        with tmp.open('wb') as fp:
            np.save(fp,motion_features(raw))
        tmp.replace(dest)
    return np.load(dest,mmap_mode="r")


def refine(s, base, nodes, scene, motion, y, tr, va, targets):
    learner = HistGradientBoostingClassifier(max_iter=180,max_leaf_nodes=15,min_samples_leaf=50,
                  l2_regularization=4,learning_rate=.05,early_stopping=False,random_state=142)
    t = np.arange(4,PRE,6)
    x = motion[tr[:,None],t]
    with threadpool_limits(limits=THREADS):
        learner.fit(x.reshape(-1,x.shape[-1]),np.repeat(y[tr],len(t)))
        curve = tab_curve(learner,motion,va)
    core = Predictor(base).predict(nodes,scene,va)["probability"]
    aux_specs, aux_curves, histories = [], [], {}
    for seed in (137,179):
        spec, history = fit_net(nodes,scene,y,tr,va,seed,24,object_targets=targets)
        aux_specs.append(spec)
        aux_curves.append(net_curve(unpack_net(spec),nodes,scene,va,spec["mu"],spec["sd"]))
        histories[str(seed)] = history
    aux = np.mean(aux_curves,axis=0)
    prior = float(y[tr].mean())
    best = -1
    for q in range(5):
        for h in range(5-q):
            weight, aux_w = q/4, h/4
            blend = (1-weight-aux_w)*core + weight*curve + aux_w*aux
            for alpha in (1.,.25,.10,.04):
                estimate = smooth(blend,alpha,prior)
                score = quality(y[va],estimate)
                if score > best:
                    best, selected = score,(weight,aux_w,alpha,estimate)
    weight, aux_w, alpha, estimate = selected
    reg = LogisticRegression(C=5,max_iter=200)
    reg.fit(logit(estimate.clip(1e-6,1-1e-6)).reshape(-1,1),np.repeat(y[va],PRE))
    coef = [max(.000001,float(reg.coef_[0,0])),float(reg.intercept_[0])]
    val_risk = expit(coef[0]*logit(estimate.clip(1e-6,1-1e-6))+coef[1])
    cut, strict = thresholds(y[va],val_risk)
    selection = dict(motion_weight=weight,aux_weight=aux_w,alpha=alpha,prior=prior,cal=coef,cut=cut,strict=strict,
                     aux_validation=quality(y[va],aux),aux_history=histories,
                     motion_validation=quality(y[va],curve),initial_validation=quality(y[va],core),
                     final_validation=best)
    base = base.copy()
    for k in ("forest","boost"):
        if base["weights"][k]==0:
            base.pop(k)
    if base["weights"]["gru"] == 0:
        base["nets"] = []
    return dict(base=base, refiner=learner if weight else None, aux_specs=aux_specs if aux_w else [], **selection),selection


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario",choices=["S01","S06","S07","S08","all"],default="all")
    opts = parser.parse_args()
    meta, raw, y, tr, va, _ = inventory()
    nodes, scene = load_encoded(raw)
    motion = cached_motion(raw)
    for s in (["S01","S06","S07","S08"] if opts.scenario=="all" else [opts.scenario]):
        p = OUT/f"{s}.joblib"
        base = joblib.load(p)
        a,b = restricted_split(s,y,meta,tr,va)
        targets = participant_targets(meta,raw,a)
        model,run = refine(s,base,nodes,scene,motion,y,a,b,targets)
        target = OUT/("collision_model.joblib" if s=="S01" else f"{s}_final.joblib")
        tmp = target.with_suffix(".tmp")
        joblib.dump(model,tmp,compress=3)
        tmp.replace(target)
        (OUT/f"{s}_refinement.json").write_text(json.dumps(run,indent=2))
        print(s,run,flush=True)
