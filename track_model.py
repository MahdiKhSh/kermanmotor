"""Train or run the track-motion ensemble on numeric DAD boxes."""
import argparse
import json
import joblib
import numpy as np
from scipy.special import expit, logit
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from dataset import OUT, inventory, load_encoded
from predict import CollisionDetector, read_boxes
from metrics import accuracy_cut, metrics, thresholds
from models import quality


def describe(clip):
    boxes = np.asarray(clip, dtype=np.float32)
    xyxy = boxes[..., :4] / [1280,720,1280,720]
    wh = np.maximum(0,xyxy[...,2:]-xyxy[...,:2])
    xy = (xyxy[...,2:]+xyxy[...,:2])*.5
    area = wh.prod(-1)
    good = area > 0
    ids = boxes[...,5]
    kind = boxes[...,4]
    positions = np.arange(len(boxes))
    pieces = []
    for lag in (2,8,20,40):
        past = np.maximum(0,positions-lag)
        matches = ((ids[:,:,None]==ids[past,None,:]) & (kind[:,:,None]==kind[past,None,:]) &
                   good[past,None,:] & good[:,:,None] & (ids[:,:,None]>0))
        idx = matches.argmax(-1)
        valid = (matches.sum(-1)==1) & (positions[:,None]>=lag)
        delta = (xy-xy[past[:,None],idx])*20/lag
        grow = np.log((area+.0001)/(area[past[:,None],idx]+.0001))*20/lag
        # Discard ambiguous, jumping tracks and keep current-frame context.
        valid &= np.linalg.norm(delta,axis=-1)<1.5
        signal = np.stack([np.abs(delta[...,0]),np.abs(delta[...,1]),grow.clip(0,4),
                           (-grow).clip(0,4),np.sqrt(area),xyxy[...,3],
                           np.sqrt(area)*grow.clip(0,4)],axis=-1)
        for group in (valid,valid&(kind==3),valid&(kind==4),valid&(kind==1)):
            values = group[...,None]*signal
            pieces.extend([group.mean(1)[:,None],values.max(1),values.sum(1)/group.sum(1).clip(1)[:,None]])
    frame = np.concatenate(pieces,axis=-1)
    cs = np.vstack([np.zeros_like(frame[:1]),np.cumsum(frame,axis=0)])
    return np.concatenate([(cs[positions+1]-cs[np.maximum(0,positions+1-k)]) /
                           np.minimum(positions+1,k)[:,None] for k in (6,24,90)],axis=1).astype('float32')


def curve(model,x):
    # Refresh every fifth frame, holding the last available estimate in between.
    sample=x[:,::5]
    p=model.predict_proba(sample.reshape(-1,sample.shape[-1]))[:,1].reshape(sample.shape[:2])
    return np.repeat(p,5,axis=1)[:,:x.shape[1]]


def blend(a,b,w):
    return expit((1-w)*logit(a.clip(.00001,.99999))+w*logit(b.clip(.00001,.99999)))


def train():
    _,raw,y,tr,va,te=inventory()
    nodes,scene=load_encoded(raw)
    previous=CollisionDetector.load()
    old=previous.batch(nodes,scene,va)['probability']
    x=np.stack([describe(d) for d in raw])
    xx=x[tr,5::10]
    yy=np.repeat(y[tr],xx.shape[1])
    best_score=quality(y[va],old)
    print('Previous validation',best_score,flush=True)
    best=(None,0.,old)
    for gamma in (.0006,.002,.006):
        estimator=make_pipeline(StandardScaler(),Nystroem(gamma=gamma,n_components=400,
                                  random_state=32),LogisticRegression(C=2,max_iter=450))
        estimator.fit(xx.reshape(-1,xx.shape[-1]),yy)
        p=curve(estimator,x[va])
        for w in (.25,.5,.75,1.):
            pr=blend(old,p,w)
            score=quality(y[va],pr)
            if score>best_score:
                best_score=score
                best=(estimator,w,pr)
    estimator,w,pr=best
    cut=accuracy_cut(y[va],pr)
    fcut,_=thresholds(y[va],pr)
    print('Locked validation',best_score,'weight',w,flush=True)
    joblib.dump((estimator,w,cut),OUT/'track_model.joblib',compress=3)
    old=previous.batch(nodes,scene,te)['probability']
    risk=blend(old,curve(estimator,x[te]),w) if w else old
    result={'validation_score':best_score,'weight':w,'accuracy_point':metrics(y[te],risk,cut),
            'f1_point':metrics(y[te],risk,fcut)}
    (OUT/'track_metrics.json').write_text(json.dumps(result,indent=2))
    print(result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--input')
    parser.add_argument('--index',type=int,default=0)
    args=parser.parse_args()
    with threadpool_limits(limits=3):
        if args.input:
            from pathlib import Path
            boxes=read_boxes(Path(args.input),args.index)
            p=CollisionDetector.load().clip(boxes)['probability']
            model,w,cut=joblib.load(OUT/'track_model.joblib')
            risk=blend(p,curve(model,describe(boxes)[None])[0],w) if w else p
            for t,v in enumerate(risk):
                print(json.dumps({'frame':t,'probability':float(v),'warning':bool(v>=cut)}))
        else:
            train()
