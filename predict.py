"""Predict from DAD boxes or aligned visual features using the GPU when available.

python predict.py --input data/batches/testing/batch_001.npz --index 0
python predict.py --input path/to/000001.txt --replay
For online use: detector = AnticipationDetector.load(); stream = detector.stream();
result = stream.step(boxes)  # [N,6] pixel xyxy, class, track ID; 1280x720, 20 Hz.
"""
import argparse
import json
from collections import deque
from pathlib import Path

import joblib
import numpy as np
import torch
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from dataset import OUT, encode
from features import FPS, geometry
from models import Predictor, calibrate, net_curve, normalize, tab_curve, unpack_net
from motion import motion_descriptor
from refine import motion_features, smooth
from supervision import CLASSES
from temporal import load_tcn, tcn_curve, temporal_context
from anticipation import AnticipationDetector, stacked_frame


def scaled(p, coef):
    return expit(coef[0]*logit(np.clip(p,1e-6,1-1e-6))+coef[1])


def uncertainty(prob,spread,unknown):
    p = np.clip(prob,1e-10,1-1e-10)
    entropy = -(p*np.log2(p)+(1-p)*np.log2(1-p))
    return np.maximum(np.clip(.75*entropy+spread,0,1),.95*unknown)


class CollisionDetector:
    def __init__(self, package):
        self.p = package
        self.core = Predictor(package["base"])
        self.extra = [unpack_net(s) for s in package["aux_specs"]]
        self.temporal = package.get("temporal",{})
        self.tcns = [load_tcn(s) for s in self.temporal.get("specs",[])]
        self.cut = self.temporal.get("cut",package["cut"])
        self.strict = self.temporal.get("strict",package["strict"])

    @classmethod
    def load(cls, path=OUT/"collision_model.joblib", device="auto"):
        if Path(path).suffix == ".joblib":
            if device == "cuda":
                raise ValueError("The legacy joblib model requires --device cpu or auto")
            return cls(joblib.load(path))
        return AnticipationDetector.load(path, device)

    def set_operating_point(self,mode):
        self.cut = {"f1":self.temporal.get("cut",self.p["cut"]),"low-far":self.strict,
                    "accuracy":self.temporal.get("accuracy_cut",self.cut)}[mode]

    def batch(self,nodes,scene,idx=None,motion=None):
        p = self.p
        idx = np.arange(len(nodes)) if idx is None else idx
        wm, wa = p["motion_weight"],p["aux_weight"]
        coeffs, curves = [],[]
        within = 0.
        if 1-wm-wa:
            base_prediction = self.core.predict(nodes,scene,idx)
            curves.append(base_prediction["probability"])
            within = (1-wm-wa)*base_prediction["disagreement"]**2
            coeffs.append(1-wm-wa)
        if wm:
            if motion is None:
                raise ValueError("This checkpoint needs numeric motion features")
            with threadpool_limits(limits=4):
                curves.append(tab_curve(p["refiner"],motion,idx))
            coeffs.append(wm)
        for net,spec in zip(self.extra,p["aux_specs"]):
            curves.append(net_curve(net,nodes,scene,idx,spec["mu"],spec["sd"]))
            coeffs.append(wa/len(self.extra))
        mixed = np.average(curves,axis=0,weights=coeffs)
        spread = np.sqrt(within+np.average((np.stack(curves)-mixed)**2,axis=0,weights=coeffs))
        prob = scaled(smooth(mixed,p["alpha"],p["prior"]),p["cal"])
        if self.tcns:
            v = self.temporal
            members = np.stack([tcn_curve(net,nodes,scene,idx,s["mu"],s["sd"])
                                for net,s in zip(self.tcns,v["specs"])])
            temporal = members.mean(0)
            w = v["weight"]
            spread = np.sqrt((1-w)*spread**2+w*members.var(0)+w*(1-w)*(prob-temporal)**2)
            prob = scaled(smooth((1-w)*prob+w*temporal,v["alpha"],v["prior"]),v["cal"])
        base = p["base"]
        dim = len(base["center"])
        distance = np.mean(((scene[idx,:,-dim:]-base["center"])/base["spread"])**2,axis=-1)
        unknown = (nodes[idx,...,0].sum(axis=-1)==0) | (distance > base["ood_cut"])
        return dict(probability=prob,warning=prob>=self.cut,uncertainty=uncertainty(prob,spread,unknown),
                    unknown=unknown)

    def clip(self,det):
        x = np.stack([stacked_frame(f) for f in det])[None]
        nodes,scene = encode(x)
        motion = motion_features(x) if self.p["motion_weight"] else None
        return {k:v[0] for k,v in self.batch(nodes,scene,motion=motion).items()}

    def stream(self):
        return RiskStream(self)


def aggregate(frame,history,windows):
    history.append(frame)
    buffer = np.stack(history)
    return np.concatenate([frame]+[buffer[-w:].mean(axis=0,dtype=np.float64) for w in windows]).astype('float32')


class RiskStream:
    def __init__(self,detector):
        self.detector = detector
        self.frames = deque(maxlen=36)
        self.scene = deque(maxlen=90)
        self.motion = deque(maxlen=60)
        self.hidden = {}
        self.embeddings = [deque(maxlen=63) for _ in detector.tcns]
        self.tcn_smooth = detector.temporal.get("prior",detector.p["prior"])
        self.smoothed = detector.p["prior"]
        self.count = 0
        self.first = None

    def _net(self, key, net, spec, obj, frame):
        obj = torch.from_numpy(obj[None,None])
        x = torch.from_numpy(normalize(frame[:len(spec['mu'])],spec["mu"],spec["sd"])[None,None])
        embed,_ = net.embed(obj,x)
        output,state = net.gru(embed,self.hidden.get(key))
        self.hidden[key] = state
        return net.classifier(output).sigmoid().item()

    @torch.inference_mode()
    def step(self,frame):
        p = self.detector.p
        b = p["base"]
        self.frames.append(stacked_frame(frame))
        frames = np.stack(self.frames)
        nodes,scene = geometry(frames[-5:])
        raw_dim = scene.shape[-1]//4
        obj = nodes[-1]
        x = aggregate(scene[-1,:raw_dim],self.scene,(8,32,90))
        curves,coeffs = [],[]
        within = 0.
        wm,wa = p["motion_weight"],p["aux_weight"]
        if 1-wm-wa:
            subweights,components = [],[]
            for name,w in b["weights"].items():
                if w == 0:
                    continue
                if name == "gru":
                    members = [self._net(("core",i),net,s,obj,x) for i,(net,s) in
                               enumerate(zip(self.detector.core.nets,b["nets"]))]
                    components.extend(members)
                    subweights.extend([w/len(members)]*len(members))
                else:
                    xx = x[:38] if name=="baseline" else x
                    components.append(b[name].predict_proba(xx[None])[0,1])
                    subweights.append(w)
            core = np.average(components,weights=subweights)
            within = (1-wm-wa)*np.average((np.array(components)-core)**2,weights=subweights)
            curves.append(float(calibrate(b,core)))
            coeffs.append(1-wm-wa)
        if wm:
            g = motion_descriptor(frames)[-1]
            motion = aggregate(g[:len(g)//3],self.motion,(16,60))
            curves.append(p["refiner"].predict_proba(motion[None])[0,1])
            coeffs.append(wm)
        for i,(net,s) in enumerate(zip(self.detector.extra,p["aux_specs"])):
            curves.append(self._net(("aux",i),net,s,obj,x))
            coeffs.append(wa/len(self.detector.extra))
        mixed = np.average(curves,weights=coeffs)
        spread = np.sqrt(within+np.average((np.array(curves)-mixed)**2,weights=coeffs))
        self.smoothed += p["alpha"]*(mixed-self.smoothed)
        prob = float(scaled(self.smoothed,p["cal"]))
        if self.detector.tcns:
            tcn = self.detector.temporal
            outputs = []
            for i,(net,spec) in enumerate(zip(self.detector.tcns,tcn["specs"])):
                ctx = torch.from_numpy(normalize(temporal_context(x),spec["mu"],spec["sd"])[None,None])
                z = net.encode(torch.from_numpy(obj[None,None]),ctx)
                self.embeddings[i].append(z)
                outputs.append(net.temporal(torch.cat(list(self.embeddings[i]),dim=1))[0,-1].sigmoid().item())
            w = tcn["weight"]
            avg = np.mean(outputs)
            spread = np.sqrt((1-w)*spread**2+w*np.var(outputs)+w*(1-w)*(prob-avg)**2)
            self.tcn_smooth += tcn["alpha"]*((1-w)*prob+w*avg-self.tcn_smooth)
            prob = float(scaled(self.tcn_smooth,tcn["cal"]))
        distance = np.mean(((x[-raw_dim:]-b["center"])/b["spread"])**2)
        unknown = bool(obj[:,0].sum()==0 or distance>b["ood_cut"])
        warning = prob>=self.detector.cut
        if warning and self.first is None:
            self.first = self.count/FPS
        self.count += 1
        return dict(probability=prob,warning=warning,uncertainty=float(uncertainty(prob,spread,unknown)),
                    unknown=unknown,first_warning_seconds=self.first)


def read_boxes(path,index=0):
    if path.suffix.lower()==".npz":
        with np.load(path,allow_pickle=False) as a:
            d = a["det"]
            return d[index] if d.ndim==4 else d
    if path.suffix.lower()!=".txt":
        raise ValueError("Input must be a numeric DAD .npz or a DAD annotation .txt")
    frames = {}
    for row in path.read_text(encoding="utf-8-sig").splitlines():
        if not row.strip():
            continue
        frame,track,kind,x1,y1,x2,y2,*_ = row.split()
        t = int(Path(frame).stem)-1
        if t < 0:
            raise ValueError("DAD text frame numbers start at 1")
        kind = int(kind) if kind.isdigit() else CLASSES.get(kind.lower(),0)
        frames.setdefault(t,[]).append([float(x1),float(y1),float(x2),float(y2),kind,float(track)])
    return np.stack([stacked_frame(frames.get(t,[])) for t in range(max(100,max(frames,default=-1)+1))])


def replay(det,result):
    import tkinter as tk
    root = tk.Tk()
    root.title("DAD collision anticipation")
    canvas = tk.Canvas(root,width=800,height=450,bg="#14212c")
    canvas.pack()
    message = tk.StringVar()
    tk.Label(root,textvariable=message,font=("Arial",12)).pack()
    time = tk.IntVar()
    running = [False]
    alarms = np.flatnonzero(result["warning"])
    def draw(*_):
        t = time.get()
        canvas.delete("all")
        for x1,y1,x2,y2,c,track in det[t]:
            if x2<=x1 or y2<=y1:
                continue
            color = "#f5bd5e" if result["warning"][t] else "#75c7c3"
            points = []
            for frame in det[max(0,t-19):t+1]:
                same = frame[(frame[:,5]==track)&(frame[:,4]==c)&(frame[:,2]>frame[:,0])]
                if len(same)==1 and track>0:
                    box = same[0].astype(float)
                    points.extend([.3125*(box[0]+box[2]),.625*box[3]])
            if len(points)>=4:
                canvas.create_line(*points,fill="#557f8a")
            canvas.create_rectangle(.625*x1,.625*y1,.625*x2,.625*y2,outline=color,width=2)
        first = f"{alarms[0]/FPS:.2f}s" if len(alarms) and alarms[0]<=t else "—"
        message.set(f"{t/FPS:.2f}s   Risk {result['probability'][t]:.3f}   Uncertainty {result['uncertainty'][t]:.2f}"
                    f"   Unknown {bool(result['unknown'][t])}   Warning {bool(result['warning'][t])}   First {first}")
    def tick():
        if running[0] and time.get()<len(det)-1:
            time.set(time.get()+1)
            root.after(round(1000/FPS),tick)
        else:
            running[0] = False
    def play():
        if running[0]:
            running[0] = False
        else:
            if time.get()==len(det)-1:
                time.set(0)
            running[0] = True
            tick()
    time.trace_add("write",draw)
    tk.Scale(root,from_=0,to=len(det)-1,orient="horizontal",variable=time,length=780).pack()
    tk.Button(root,text="Play / pause",command=play).pack()
    draw()
    root.mainloop()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--index",type=int,default=0)
    parser.add_argument("--model",type=Path,help="Override the checkpoint selected for the input modality")
    parser.add_argument("--device",choices=("auto","cuda","cpu"),default="auto")
    parser.add_argument("--mode",choices=("auto","numeric","visual"),default="auto",
                        help="Auto uses visual features when the input NPZ includes DAD's data tensor")
    parser.add_argument("--visual-input",type=Path,help="Aligned [T,20,4096] or [B,T,20,4096] NPY file")
    parser.add_argument("--replay",action="store_true")
    parser.add_argument("--operating-point",choices=("f1","accuracy","low-far"),default="f1")
    args = parser.parse_args()
    boxes = read_boxes(args.input,args.index)
    visual = None
    if args.visual_input is not None:
        visual = np.load(args.visual_input, mmap_mode="r", allow_pickle=False)
    elif args.mode != "numeric" and args.input.suffix.lower() == ".npz" and (
        args.model is None or args.model.suffix != ".joblib"
    ):
        with np.load(args.input, allow_pickle=False) as archive:
            if "data" in archive:
                visual = archive["data"]
    if args.mode == "visual" and visual is None:
        from prepare_visual import archived_appearance
        try:
            visual = archived_appearance(args.input, args.index, boxes)
        except (FileNotFoundError, ValueError, KeyError) as error:
            parser.error(str(error))
    if args.mode == "numeric" and visual is not None:
        parser.error("--visual-input requires auto or visual mode")
    if visual is not None:
        visual = visual[args.index] if visual.ndim == 4 else visual
        if visual.shape != (len(boxes), 20, 4096):
            parser.error("Appearance must contain one [20,4096] tensor per detection frame")
    mode = "visual" if visual is not None else "numeric"
    detector = CollisionDetector.load(args.model or OUT/f"anticipation_{mode}.pt", args.device)
    detector.set_operating_point(args.operating_point)
    if visual is not None and not isinstance(detector, AnticipationDetector):
        parser.error("The legacy model accepts numeric detections only")
    prediction = detector.clip(boxes) if visual is None else detector.clip(boxes, visual)
    if args.replay:
        replay(boxes,prediction)
    else:
        first = None
        for t in range(len(boxes)):
            if prediction["warning"][t] and first is None:
                first = t/FPS
            print(json.dumps({"seconds":t/FPS,**{k:v[t].item() for k,v in prediction.items()},
                              "first_warning_seconds":first},allow_nan=False))
