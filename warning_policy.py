"""Select a causal warning policy by validation accuracy, breaking ties by AP."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.signal import lfilter
from sklearn.metrics import average_precision_score
from dataset import OUT,inventory,load_encoded
from predict import CollisionDetector,read_boxes
from metrics import accuracy_cut,metrics


def score(p,alpha,trend):
    smooth=lfilter([alpha],[1,alpha-1],p,axis=1,zi=np.full((len(p),1),.35*(1-alpha)))[0]
    history=np.cumsum(p,axis=1)/np.arange(1,p.shape[1]+1)
    return np.clip(smooth+trend*(smooth-history),0,1)


def fit():
    _,raw,y,tr,va,te=inventory()
    n,x=load_encoded(raw)
    model=CollisionDetector.load()
    val=model.batch(n,x,va)['probability']
    best=(-1,-1)
    for alpha in (1.,.2,.08,.03,.015):
        for trend in (0.,.5,1.,2.):
            s=score(val,alpha,trend)
            cut=accuracy_cut(y[va],s)
            peak=s.max(axis=1)
            key=((peak>=cut)==y[va]).mean(),average_precision_score(y[va],peak)
            if key>best:
                best=key
                config=dict(alpha=alpha,trend=trend,cut=cut)
    (OUT/'warning_policy.json').write_text(json.dumps(config))
    test=model.batch(n,x,te)['probability']
    result=metrics(y[te],score(test,config['alpha'],config['trend']),config['cut'])
    print(config,best,result)
    (OUT/'warning_policy_metrics.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',type=Path)
    parser.add_argument('--index',type=int,default=0)
    args=parser.parse_args()
    if args.input:
        config=json.loads((OUT/'warning_policy.json').read_text())
        p=CollisionDetector.load().clip(read_boxes(args.input,args.index))['probability']
        s=score(p[None],config['alpha'],config['trend'])[0]
        for t,(risk,value) in enumerate(zip(p,s)):
            print(json.dumps(dict(frame=t,probability=float(risk),warning_score=float(value),warning=bool(value>=config['cut']))))
    else:
        fit()
