import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
from features import FPS, PRE


def thresholds(y, risk):
    peak = risk.max(axis=1)
    precision, recall, cuts = precision_recall_curve(y, peak)
    f = 2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1], 1e-9)
    f1_cut = cuts[np.flatnonzero(f >= f.max()-1e-12)[-1]]
    negatives = np.sort(peak[y == 0])[::-1]
    limit = np.nextafter(float(negatives[int(.10*len(negatives))]), np.inf)
    return float(f1_cut), float(limit)


def accuracy_cut(y, risk):
    scores = risk.max(axis=1)
    cuts = np.r_[np.unique(scores),np.nextafter(scores.max(),np.inf)]
    correct = ((scores[:,None]>=cuts[None,:])==y[:,None]).sum(axis=0)
    # Prefer more recall in an exact accuracy tie.
    return float(cuts[np.argmax(correct)])


def metrics(y, risk, threshold):
    risk = np.asarray(risk, dtype=np.float64)
    alarm = risk >= threshold
    detected = alarm.any(axis=1)
    true = (y == 1)
    tp = int((true & detected).sum())
    fp = int((~true & detected).sum())
    fn = int(true.sum()-tp)
    tn = int((~true).sum()-fp)
    peak = risk.max(axis=1)
    lead = (PRE - alarm.argmax(1)[true & detected])/FPS
    return dict(n=len(y), positives=int(true.sum()), tp=tp, fp=fp, fn=fn, tn=tn,
                accuracy=(tp+tn)/len(y), precision=tp/max(1, tp+fp), recall=tp/max(1,tp+fn),
                f1=2*tp/max(1,2*tp+fp+fn), false_alarm_rate=fp/max(1,fp+tn),
                missed_target=fn/max(1,fn+tp), ap=float(average_precision_score(y,peak)),
                auroc=float(roc_auc_score(y,peak)), lead_seconds=float(lead.mean()) if tp else None,
                brier_prefix=float(np.mean((risk-y[:,None])**2)),
                brier_peak=float(np.mean((peak-y)**2)))


def recall_mean_tta(y, risk):
    # Discrete integral over positive recall increments. Each threshold is one
    # positive peak, and tied peaks enter as a group. Unlike fixed-cut TTA,
    # this score integrates first-crossing times over operating points.
    pos = risk[y == 1]
    cuts, counts = np.unique(pos.max(axis=1), return_counts=True)
    value = 0.
    for cut, count in zip(cuts, counts):
        alarms = pos >= cut
        lead = (PRE - alarms.argmax(axis=1)[alarms.any(axis=1)])/FPS
        value += lead.mean()*count/len(pos)
    return float(value)


def bootstrap(y, risk, cut, groups, n=1000):
    # Resample clip identities, keeping duplicated IDs within one bootstrap unit.
    rng = np.random.default_rng(2901)
    _, inverse = np.unique(groups, return_inverse=True)
    blocks = [np.flatnonzero(inverse == j) for j in range(inverse.max()+1)]
    values = []
    for _ in range(n):
        idx = np.concatenate([blocks[k] for k in rng.integers(len(blocks), size=len(blocks))])
        lab, pr = y[idx], risk[idx]
        hits = (pr >= cut).any(1)
        positive_hit = hits & (lab == 1)
        if positive_hit.any() and len(np.unique(lab)) == 2:
            values.append([average_precision_score(lab,pr.max(1)), (hits == lab).mean(),
                           ((PRE-(pr>=cut).argmax(1)[positive_hit])/FPS).mean()])
    return {key:list(np.quantile(np.array(values)[:,i], [.025,.975])) for i,key in
            enumerate(("ap","accuracy","lead_seconds"))}
