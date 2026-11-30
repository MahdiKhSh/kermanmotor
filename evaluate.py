"""Evaluate frozen checkpoints on DAD. Outputs machine-readable scores and clip predictions."""
import json
import platform
import time
import numpy as np
import scipy
import sklearn
import torch
from threadpoolctl import threadpool_limits

from dataset import OUT, inventory, load_encoded, encode
from features import FPS, PRE
from metrics import metrics, bootstrap, recall_mean_tta
from models import tab_curve
from predict import CollisionDetector
from refine import cached_motion, motion_features
from features import perturb


def summarize(y,p,cut):
    summary = metrics(y,p["probability"],cut)
    summary["recall_integrated_mtta_s"] = recall_mean_tta(y,p["probability"])
    summary["unknown_frame_fraction"] = float(p["unknown"].mean())
    summary["mean_uncertainty"] = float(p["uncertainty"].mean())
    return summary


def check_causal_and_time(detector,raw):
    # Single-stream timings include geometry, model, temporal state, OOD and alarm.
    durations = []
    error = 0.
    with threadpool_limits(limits=1):
        for i,d in enumerate(raw):
            batch = detector.clip(d)
            stream = detector.stream()
            output = []
            for frame in d:
                t0 = time.perf_counter_ns()
                result = stream.step(frame)
                if i:
                    durations.append((time.perf_counter_ns()-t0)/1e6)
                output.append(result["probability"])
            error = max(error,float(np.max(np.abs(batch["probability"]-output))))
            for length in (1,17,43,71):
                prefix = detector.clip(d[:length])
                np.testing.assert_allclose(prefix["probability"],batch["probability"][:length],atol=1e-5,rtol=1e-5)
    if error>.0001:
        raise AssertionError(f"Batch / stream differ by {error}")
    return dict(stream_frames=len(durations),median_ms=float(np.median(durations)),
                p95_ms=float(np.quantile(durations,.95)),mean_ms=float(np.mean(durations)),
                max_batch_stream_abs_error=error)


def main():
    meta,raw,y,tr,va,test=inventory()
    nodes,scene=load_encoded(raw)
    motion=cached_motion(raw)
    paths = {s:OUT/("collision_model.joblib" if s=="S01" else f"{s}_final.joblib")
             for s in ("S01","S06","S07","S08")}
    if not all((OUT/f"{s}_temporal.json").exists() for s in paths):
        raise RuntimeError("Complete train.py, refine.py and fit_temporal.py before test evaluation")
    det=CollisionDetector.load(paths["S01"])
    out=det.batch(nodes,scene,test,motion)
    risk=out["probability"]
    test_y=y[test]
    full=summarize(test_y,out,det.cut)
    full["bootstrap_95"]=bootstrap(test_y,risk,det.cut,
                                 [f"{y[i]}-{meta[i]['clip_id']}" for i in test])
    result=dict(S01=full, cut=det.cut, conservative_cut=det.strict,
                conservative=metrics(test_y,risk,det.strict),
                accuracy_cut=det.temporal["accuracy_cut"],
                accuracy_operating_point=metrics(test_y,risk,det.temporal["accuracy_cut"]),
                model_bytes=paths["S01"].stat().st_size,
                train=len(tr),validation=len(va),test=len(test),
                fps=FPS,preimpact_frames=PRE,software=dict(python=platform.python_version(),
                torch=torch.__version__,sklearn=sklearn.__version__,scipy=scipy.__version__,numpy=np.__version__))
    with threadpool_limits(limits=4):
        base=det.p["base"]
        basic=tab_curve(base["baseline"],scene[:,:,:38],test)
        result["baseline"]=metrics(test_y,basic,base["base_cut"])
    print("S01",full,"baseline",result["baseline"],flush=True)
    for s in ("S02","S03","S04","S05","S09"):
        rng=np.random.default_rng(418)
        changed=np.stack([perturb(raw[i],s,rng) for i in test])
        n,h=encode(changed)
        m=motion_features(changed) if det.p["motion_weight"] else None
        scenario=det.batch(n,h,motion=m)
        result[s]=summarize(test_y,scenario,det.cut)
        if s=="S04":
            np.testing.assert_array_equal(scenario["probability"],risk)
        print(s,"AP",round(result[s]["ap"],4),flush=True)
    density=np.array([m["initial_density"] for m in meta])
    for s in ("S06","S07","S08"):
        model=CollisionDetector.load(paths[s])
        density_cut=float(np.quantile(density[tr],.75))
        subset=test[density[test]>=density_cut] if s=="S08" else test
        scenario=model.batch(nodes,scene,subset,motion)
        result[s]=summarize(y[subset],scenario,model.cut)
        if s=="S08":
            result[s]["density_cut"]=density_cut
            result[s]["all_train_model_on_same_subset"]=metrics(y[subset],risk[density[test]>=density_cut],det.cut)
        print(s,"AP",round(result[s]["ap"],4),flush=True)
    result["S10"]={}
    for seconds in (.5,1.,1.5,2.,3.,4.):
        # Frame t arrives t/FPS seconds after frame zero. Include the deadline.
        stop=min(PRE,PRE-int(seconds*FPS)+1)
        result["S10"][str(seconds)]=metrics(test_y,risk[:,:stop],det.cut)
    # Benchmark on validation clips, independent of the final test sample.
    result["cpu"]=check_causal_and_time(det,raw[va[:9]])
    result["signal_empty_test_clips"]=int(sum(meta[i]["empty"] for i in test))
    result["weak_baseline_majority_accuracy"]=float((1-test_y).mean())
    np.savez_compressed(OUT/"test_predictions.npz",labels=test_y,probability=risk,baseline=basic,
                        uncertainty=out["uncertainty"],unknown=out["unknown"],index=test)
    tmp=OUT/"metrics.tmp"
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False))
    tmp.replace(OUT/"metrics.json")
    print("CPU",result["cpu"],flush=True)


if __name__=="__main__":
    main()
