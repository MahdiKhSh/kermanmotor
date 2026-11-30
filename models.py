"""Numeric adaptations of dynamic object attention, recurrent risk and temporal consistency.

Chan et al., ACCV 2016: https://github.com/smallcorgi/Anticipating-Accidents
Bao et al., ACM MM 2020: https://arxiv.org/abs/2008.00334
Suzuki et al., CVPR 2018 (adaptive loss; here the weights are fixed):
https://openaccess.thecvf.com/content_cvpr_2018/html/Suzuki_Anticipating_Traffic_Accidents_CVPR_2018_paper.html
Zou et al., CVPR 2026 (training-time future consistency):
https://openaccess.thecvf.com/content/CVPR2026/html/Zou_RiskProp_Collision-Anchored_Self-Supervised_Risk_Propagation_For_Early_Accident_Anticipation_CVPR_2026_paper.html
The uncertainty score here uses ensemble disagreement and entropy, not a Bayesian GNN.
"""
import copy
import numpy as np
import torch
from torch import nn
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from features import PRE
from metrics import thresholds

THREADS = 4


def quality(y, risk):
    # Give equal total weight to full-prefix AP and two early deadlines.
    return float(sum(w*average_precision_score(y,risk[:, :n].max(1))
                     for w,n in ((.5,90),(.25,70),(.25,50))))


class ObjectGRU(nn.Module):
    def __init__(self, nfeat, scene_dim):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(nfeat-1, 40), nn.LayerNorm(40), nn.SiLU(),
                                     nn.Linear(40,32), nn.SiLU())
        self.attention = nn.Linear(32,1)
        self.scene = nn.Sequential(nn.Linear(scene_dim,32), nn.LayerNorm(32), nn.SiLU())
        self.gru = nn.GRU(96, 48, batch_first=True)
        self.classifier = nn.Sequential(nn.Dropout(.18), nn.Linear(48,1))

    def embed(self, obj, scene):
        valid = obj[..., :1] > .5
        z = self.project(obj[..., 1:])
        logits = self.attention(z)
        att = logits.masked_fill(~valid,-1e4).softmax(dim=2)*valid
        pool = torch.cat([(att*z).sum(2), (z*valid).amax(2), self.scene(scene)], dim=-1)
        return pool, logits.squeeze(-1)

    def forward(self, obj, scene, return_objects=False):
        pool, obj_logits = self.embed(obj, scene)
        h, _ = self.gru(pool)
        logits = self.classifier(h).squeeze(-1)
        return (logits, obj_logits) if return_objects else logits


def normalize(x, mu, sd):
    return np.clip((x-mu)/sd, -6, 6)


def net_curve(net, nodes, scene, idx, mu, sd):
    net.eval()
    curves = []
    with torch.inference_mode():
        for start in range(0,len(idx),24):
            ids = idx[start:start+24]
            x = torch.from_numpy(np.array(nodes[ids],copy=True))
            h = torch.from_numpy(normalize(scene[ids,:, :len(mu)],mu,sd))
            curves.append(net(x,h).sigmoid().numpy())
    return np.concatenate(curves)


def fit_net(nodes, scene, y, tr, va, seed, epochs, object_targets=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d = scene.shape[-1]//4
    observed = scene[tr, ::5, :d]
    mu, sd = observed.mean((0,1)), observed.std((0,1)).clip(.025)
    net = ObjectGRU(nodes.shape[-1], d)
    opt = torch.optim.AdamW(net.parameters(), lr=.0015, weight_decay=.007)
    best = -1
    history = []
    best_epoch = 0
    for ep in range(epochs):
        net.train()
        order = rng.permutation(tr)
        for start in range(0,len(tr),24):
            idx = order[start:start+24]
            # Same random stride offset for the batch. The online RNN always
            # observes every frame; subsampling applies to the supervised loss only.
            obj = torch.from_numpy(np.array(nodes[idx],copy=True))
            x = torch.from_numpy(normalize(scene[idx,:, :d],mu,sd))
            labels = torch.from_numpy(y[idx].astype('float32'))[:,None]
            if object_targets is None:
                logits = net(obj,x)
            else:
                logits, obj_logits = net(obj,x,return_objects=True)
            time = torch.arange(logits.shape[1])/20
            weight = .55 + .45*torch.exp((time - (PRE-1)/20)/1.8)
            w = 1 + labels*(weight-1)
            loss_bce = nn.functional.binary_cross_entropy_with_logits(logits,labels.expand_as(logits),reduction='none')
            offset = int(rng.integers(3))
            loss = (loss_bce*w)[:,offset::3].mean()
            # Adjacent-frame agreement inspired by risk propagation. Targets
            # use t+1 only in the training objective and never in inference.
            p = logits.sigmoid()
            loss = loss + .12*((p[:,:-1]-p[:,1:].detach())**2).mean()
            if object_targets is not None:
                target = torch.from_numpy(object_targets[idx])
                mask = target >= 0
                aux = nn.functional.binary_cross_entropy_with_logits(obj_logits,target.clamp_min(0).float(),
                                                                      reduction="none")
                weights = mask*(1+3*(target==1))
                loss = loss + .25*(aux*weights).sum()/weights.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.)
            opt.step()
        curve = net_curve(net,nodes,scene,va,mu,sd)
        q = quality(y[va],curve)
        history.append(round(q,6))
        if q > best + .0001:
            best, state, best_epoch = q, copy.deepcopy(net.state_dict()), ep+1
        if ep+1-best_epoch >= 7:
            break
        if ep+1 in (9,16):
            for group in opt.param_groups:
                group['lr'] *= .50
    net.load_state_dict(state)
    print(f"GRU {seed} best epoch {best_epoch}, validation composite AP {best:.4f}",flush=True)
    return dict(state={k:v.detach().numpy() for k,v in state.items()},mu=mu,sd=sd,nfeat=nodes.shape[-1]), history


def unpack_net(spec):
    net = ObjectGRU(spec['nfeat'],len(spec['mu']))
    net.load_state_dict({k:torch.from_numpy(v) for k,v in spec['state'].items()})
    return net.eval()


def tab_curve(model, scene, idx):
    values = []
    for off in range(0,len(idx),24):
        x = scene[idx[off:off+24]]
        values.append(model.predict_proba(x.reshape(-1,x.shape[-1]))[:,1].reshape(x.shape[:2]))
    return np.concatenate(values)


def fit_models(nodes, scene, y, tr, va, epochs=24, seeds=(41,83)):
    torch.set_num_threads(THREADS)
    t = np.arange(3,PRE,6)
    xt = scene[tr[:,None],t]
    xx, yy = xt.reshape(-1,xt.shape[-1]), np.repeat(y[tr],len(t))
    out = {}
    curves, logs = {}, {}
    with threadpool_limits(limits=THREADS):
        # Baseline uses only counts, simple current-frame geometry and motion.
        base = make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=400))
        base.fit(xx[:,:38], yy)
        out["baseline"] = base
        curves["baseline"] = tab_curve(base,scene[:,:,:38],va)
        for name, learner in [
            ("boost",HistGradientBoostingClassifier(max_iter=180, learning_rate=.055,
             max_leaf_nodes=15,min_samples_leaf=55,l2_regularization=3,early_stopping=False,random_state=87)),
            ("forest",ExtraTreesClassifier(n_estimators=160,max_features=.55,min_samples_leaf=14,
             max_depth=16,n_jobs=THREADS,random_state=88))]:
            learner.fit(xx, yy)
            out[name] = learner
            curves[name] = tab_curve(learner,scene,va)
            print(name, "validation composite AP",round(quality(y[va],curves[name]),4),flush=True)
        out["nets"] = []
        runs = []
        for seed in seeds:
            spec, hist = fit_net(nodes,scene,y,tr,va,seed,epochs)
            out["nets"].append(spec)
            runs.append(net_curve(unpack_net(spec),nodes,scene,va,spec['mu'],spec['sd']))
            logs[str(seed)] = hist
        curves["gru"] = np.mean(runs,axis=0)
    # Search a coarse simplex on validation only. Include the simple baseline.
    names = ["boost","forest","gru","baseline"]
    grid = [(a,b,c,4-a-b-c) for a in range(5) for b in range(5-a) for c in range(5-a-b)]
    candidates = []
    for integers in grid:
        weights = np.asarray(integers)/4
        mixed = sum(w*curves[n] for w,n in zip(weights,names) if w)
        candidates.append((quality(y[va],mixed),weights,mixed))
    _, weights, mixed = max(candidates,key=lambda row:row[0])
    out["weights"] = dict(zip(names,weights.tolist()))
    # Platt scaling of a prefix's probability of a positive clip.
    cal = LogisticRegression(C=5,max_iter=200)
    cal.fit(logit(mixed.clip(1e-5,1-1e-5)).reshape(-1,1), np.repeat(y[va],mixed.shape[1]))
    out["cal"] = [max(1e-6,float(cal.coef_[0,0])),float(cal.intercept_[0])]
    prob = calibrate(out,mixed)
    out["cut"],out["conservative"] = thresholds(y[va],prob)
    out["base_cut"], _ = thresholds(y[va],curves["baseline"])
    # A diagonal distance for distribution shift, estimated from training only.
    dim = scene.shape[-1]//4
    x = scene[tr,::6,-dim:]
    out["center"] = x.mean((0,1))
    out["spread"] = x.std((0,1)).clip(.035)
    out["ood_cut"] = float(np.quantile(np.mean(((x-out["center"])/out["spread"])**2,axis=-1), .975))
    return out, dict(gru_history=logs,candidates={k:quality(y[va],v) for k,v in curves.items()},
                     chosen_quality=quality(y[va],mixed), weights=out["weights"],
                     validation_cut=out["cut"], conservative_cut=out["conservative"])


def calibrate(model,p):
    a,b = model["cal"]
    return expit(a*logit(np.asarray(p,dtype='float64').clip(1e-5,1-1e-5))+b)


class Predictor:
    def __init__(self, model):
        torch.set_num_threads(THREADS)
        self.model = model
        self.nets = [unpack_net(s) for s in model["nets"]] if model["weights"]["gru"] else []

    def predict(self, nodes, scene, idx=None):
        m = self.model
        idx = np.arange(len(nodes)) if idx is None else idx
        curves, weights = [], []
        with threadpool_limits(limits=THREADS):
            for name, w in m["weights"].items():
                if not w:
                    continue
                if name == "gru":
                    for net,s in zip(self.nets,m["nets"]):
                        curves.append(net_curve(net,nodes,scene,idx,s["mu"],s["sd"]))
                        weights.append(w/len(self.nets))
                else:
                    x = scene[:,:,:38] if name == "baseline" else scene
                    curves.append(tab_curve(m[name],x,idx))
                    weights.append(w)
        mixed = np.average(curves,axis=0,weights=weights)
        prob = calibrate(m,mixed)
        disagreement = np.sqrt(np.average((np.stack(curves)-mixed)**2,axis=0,weights=weights))
        entropy = -(prob*np.log2(prob)+(1-prob)*np.log2(1-prob))
        dim = len(m["center"])
        distance = np.mean(((scene[idx,:,-dim:]-m["center"])/m["spread"])**2,axis=-1)
        no_boxes = nodes[idx,...,0].sum(axis=-1) == 0
        unknown = no_boxes | (distance > m["ood_cut"])
        uncertainty = np.maximum(np.clip(.75*entropy+disagreement,0,1), unknown*.95)
        return dict(probability=prob, warning=prob>=m["cut"], uncertainty=uncertainty,
                    disagreement=disagreement,unknown=unknown, ood_distance=distance)
