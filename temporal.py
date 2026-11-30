"""Object-interaction encoder and causal dilated temporal convolutions for DAD.

Related designs: Thakur et al., WACV 2024, nested interaction graphs:
https://openaccess.thecvf.com/content/WACV2024/html/Thakur_GraphGraph_A_Nested_Graph-Based_Framework_for_Early_Accident_Anticipation_WACV_2024_paper.html
Zhao et al., NeurIPS 2025, multiple future deadlines and false-alarm-aware evaluation:
https://papers.nips.cc/paper_files/paper/2025/hash/0d29fdaf83ee24f9fa22d7a255bf75e7-Abstract-Conference.html
The model below is a geometry-only candidate with a multi-prefix ranking objective.
"""
import copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from models import normalize, quality


class InteractionTCN(nn.Module):
    def __init__(self, nfeat, scene_dim):
        super().__init__()
        self.objects = nn.Sequential(nn.Linear(nfeat-1,32),nn.LayerNorm(32),nn.GELU())
        self.edges = nn.Sequential(nn.Linear(68,32),nn.LayerNorm(32),nn.GELU())
        self.select = nn.Linear(32,1)
        self.context = nn.Sequential(nn.Linear(scene_dim,32),nn.LayerNorm(32),nn.GELU())
        self.combine = nn.Linear(96,48)
        self.dilations = (1,2,4,8,16)
        self.layers = nn.ModuleList(nn.Conv1d(48,48,3,dilation=d) for d in self.dilations)
        self.norms = nn.ModuleList(nn.LayerNorm(48) for _ in self.dilations)
        self.head = nn.Linear(48,1)

    def encode(self,obj,scene):
        valid = obj[...,0]>.5
        z = self.objects(obj[...,1:])
        xy = obj[...,1:3]
        with torch.no_grad():
            # Relative displacement to the closest valid neighbour is already
            # computed by the geometry encoder (channels 12 and 13).
            target = xy-obj[...,12:14]
            gap = ((target.unsqueeze(-2)-xy.unsqueeze(-3))**2).sum(-1)
            gap = gap.masked_fill(~valid.unsqueeze(-2),1e4)
            neighbor = gap.argmin(-1)
        nz = torch.gather(z,2,neighbor.unsqueeze(-1).expand_as(z))
        has = (valid.sum(-1)>1)[...,None,None]
        local = self.edges(torch.cat([z,nz*has,obj[...,12:16]],-1))
        weight = self.select(local).masked_fill(~valid[...,None],-1e4).softmax(2)*valid[...,None]
        pooled = torch.cat([(local*weight).sum(2),(local*valid[...,None]).amax(2),self.context(scene)],-1)
        return self.combine(pooled)

    def temporal(self,z):
        for conv,norm,dil in zip(self.layers,self.norms,self.dilations):
            y = conv(F.pad(z.transpose(1,2),(2*dil,0))).transpose(1,2)
            z = norm(z+F.dropout(F.gelu(y),p=.15,training=self.training))
        return self.head(z).squeeze(-1)

    def forward(self,obj,scene):
        return self.temporal(self.encode(obj,scene))


def load_tcn(spec):
    net = InteractionTCN(spec["nfeat"],len(spec["mu"]))
    net.load_state_dict({k:torch.from_numpy(v) for k,v in spec["state"].items()})
    return net.eval()


def temporal_context(scene):
    # Instantaneous and intermediate trailing averages capture motion at two scales.
    d = scene.shape[-1]//4
    return np.concatenate([scene[...,:d],scene[...,2*d:3*d]],axis=-1)


def tcn_curve(net,nodes,scene,idx,mu,sd):
    net.eval()
    output = []
    with torch.inference_mode():
        for start in range(0,len(idx),16):
            selected = idx[start:start+16]
            obj = torch.from_numpy(np.array(nodes[selected],copy=True))
            ctx = torch.from_numpy(normalize(temporal_context(scene[selected]),mu,sd))
            output.append(net(obj,ctx).sigmoid().numpy())
    return np.concatenate(output)


def train_tcn(nodes,scene,y,tr,va,seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    data = temporal_context(scene[tr,::6])
    mu, sd = data.mean((0,1)),data.std((0,1)).clip(.025)
    net = InteractionTCN(nodes.shape[-1],len(mu))
    opt = torch.optim.AdamW(net.parameters(),lr=.0007,weight_decay=.015)
    best, epoch_best = -1,0
    record = []
    for epoch in range(22):
        net.train()
        order = rng.permutation(tr)
        for start in range(0,len(tr),24):
            ids = order[start:start+24]
            obj = torch.from_numpy(np.array(nodes[ids],copy=True))
            ctx = torch.from_numpy(normalize(temporal_context(scene[ids]),mu,sd))
            truth = torch.from_numpy(y[ids].astype('float32'))
            logits = net(obj,ctx)
            # Top-k weak supervision for three prefix lengths. Negatives penalize
            # false risk spikes, while positive clips can be ambiguous early on.
            losses = []
            for stop in (50,70,90):
                k = max(1,stop//8)
                pooled = logits[:,:stop].topk(k,dim=1).values.mean(1)
                losses.append(F.binary_cross_entropy_with_logits(pooled,truth))
            dense = F.binary_cross_entropy_with_logits(logits,truth[:,None].expand_as(logits))
            loss = .5*dense+.5*torch.stack(losses).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2)
            opt.step()
        preds = tcn_curve(net,nodes,scene,va,mu,sd)
        q = quality(y[va],preds)
        record.append(round(q,6))
        if q>best+.0001:
            state,best,epoch_best = copy.deepcopy(net.state_dict()),q,epoch+1
        if epoch+1-epoch_best>=6:
            break
        if epoch+1 in (7,13):
            for group in opt.param_groups:
                group["lr"]*=.5
    print("TCN",seed,"validation",round(best,4),"epoch",epoch_best,flush=True)
    return dict(state={k:v.numpy() for k,v in state.items()},mu=mu,sd=sd,nfeat=nodes.shape[-1]), record
