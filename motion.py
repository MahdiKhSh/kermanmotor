"""Multi-lag image-plane motion descriptors for geometric near-collision prediction."""
import numpy as np
from features import FPS, SCALE, trailing_mean


def motion_descriptor(det):
    raw = np.asarray(det,dtype=np.float32)
    b = np.clip(np.nan_to_num(raw[...,:4]/SCALE),0,1)
    size = np.maximum(0,b[...,2:]-b[...,:2])
    valid = (size > 0).all(-1)
    xy = (b[...,:2]+b[...,2:])*.5
    area = size.prod(-1)
    cls = np.nan_to_num(raw[...,4])
    T, K = valid.shape
    pair = valid[:,:,None] & valid[:,None,:] & ~np.eye(K,dtype=bool)[None]
    delta = xy[:,:,None]-xy[:,None,:]
    pair_size = np.maximum(.035,(size[:,:,None]+size[:,None,:])*.5)
    edge_separation = np.linalg.norm(np.maximum(0,np.abs(delta)-pair_size),axis=-1)
    adjacent = np.where(pair,np.exp(-8*edge_separation),0)
    features = []
    for lag in (5,15,35):
        prev = np.maximum(np.arange(T)-lag,0)
        dt = np.maximum(np.arange(T)-prev,1)[:,None]/FPS
        dx = xy[:,:,None] - xy[prev,None,:]
        logratio = np.log((size[:,:,None]+.005)/(size[prev,None,:]+.005))
        # Scale-aware matching retains perspective changes and tolerates tracker-ID switches.
        shift = np.linalg.norm(dx/(.04+.5*(size[:,:,None]+size[prev,None,:])),axis=-1)
        cost = shift + .65*np.abs(logratio).sum(-1) + 2*(cls[:,:,None]!=cls[prev,None,:])
        cost = np.where(valid[prev,None,:],cost,1e4)
        j = cost.argmin(-1)
        keep = valid & (np.arange(T)[:,None] >= lag) & (cost.min(-1) < 2.5)
        v = ((xy-xy[prev[:,None],j])/dt[...,None]).clip(-2,2)*keep[...,None]
        g = (np.log((area+.0001)/(area[prev[:,None],j]+.0001))/dt).clip(-5,5)*keep
        count = keep.sum(1).clip(1)
        ego = v.sum(1)/count[:,None]
        free_v = (v-ego[:,None])*keep[...,None]
        rv = v[:,:,None]-v[:,None,:]
        vv = (rv**2).sum(-1)
        closest_time = -(delta*rv).sum(-1)/np.maximum(vv,.0001)
        ahead = delta+rv*closest_time.clip(0,1.5)[...,None]
        clearance = np.linalg.norm(np.maximum(0,np.abs(ahead)-pair_size),axis=-1)
        active = pair & keep[:,:,None] & keep[:,None,:] & (closest_time>0) & (vv>.0004)
        proximity = np.where(active,np.exp(-10*clearance-closest_time.clip(0,5)),0)
        closing = np.where(active,(edge_separation-clearance).clip(0)*adjacent,0)
        approach = np.where(active,-(delta*rv).sum(-1)/np.maximum(.02,np.linalg.norm(delta,axis=-1)),0)
        importance = np.sqrt(area)*(.4+1-np.abs(xy[...,0]-.5)*2)
        speed = np.linalg.norm(free_v,axis=-1)
        f = np.stack([np.abs(v[...,0]), np.abs(v[...,1]), speed, g.clip(0)/5, (-g).clip(0)/5,
                      importance, speed*importance, g.clip(0)*importance,
                      proximity.max(-1), closing.max(-1), approach.max(-1)],axis=-1)
        features.extend([np.abs(ego),np.mean(keep,axis=1,keepdims=True)])
        for mask in (valid,(cls==3)&valid,(cls==4)&valid,((cls==1)|(cls==2))&valid):
            values = f*mask[...,None]
            features.extend([values.max(1),values.sum(1)/mask.sum(1).clip(1)[:,None]])
    frame = np.concatenate(features,axis=-1).astype('float32')
    return np.concatenate([frame,trailing_mean(frame,16),trailing_mean(frame,60)],axis=-1).astype('float32')
