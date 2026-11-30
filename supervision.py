"""Training-only alignment of manual accident-participant labels with DAD detections."""
import zipfile
import numpy as np
from features import PRE
from prepare_dad import DATA

CLASSES = {"person":1, "bike":2, "motorbike":3, "car":4, "bus":5}


def participant_targets(meta, raw, train):
    targets = np.full(raw.shape[:3],-1,dtype=np.int8)
    with zipfile.ZipFile(DATA/"annotation.zip") as archive:
        for i in train:
            m, det = meta[i],raw[i].astype('float32')
            valid = (det[...,2]>det[...,0]) & (det[...,3]>det[...,1])
            if not m["y"]:
                targets[i][valid] = 0
                continue
            frames = [[] for _ in range(PRE)]
            for line in archive.read("annotation/"+m["clip_id"]+".txt").splitlines():
                parts = line.split()
                if len(parts)!=8 or not parts[0].isdigit():
                    continue
                t = int(parts[0])-1
                c = CLASSES.get(parts[2].decode().lower())
                if 0<=t<PRE and c and parts[7] in (b"0",b"1"):
                    frames[t].append([*map(float,parts[3:7]),c,int(parts[7])])
            for t, rows in enumerate(frames):
                if not rows:
                    continue
                gt = np.array(rows,dtype='float32')
                box = det[t,:,:4]
                inter = np.maximum(0,np.minimum(box[:,None,2:],gt[None,:,2:4])-
                                   np.maximum(box[:,None,:2],gt[None,:,:2])).prod(-1)
                area = np.maximum(0,box[:,2:]-box[:,:2]).prod(-1)
                target_area = np.maximum(0,gt[:,2:4]-gt[:,:2]).prod(-1)
                iou = inter/np.maximum(1,area[:,None]+target_area[None,:]-inter)
                iou *= det[t,:,4:5]==gt[None,:,4]
                best = iou.argmax(1)
                use = (iou.max(1)>=.45) & valid[t]
                targets[i,t,use] = gt[best[use],5].astype('int8')
    return targets
