import argparse
import json

import joblib
import numpy as np

from dataset import OUT, inventory, load_encoded, audit_annotations, restricted_split
from models import fit_models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario",choices=["S01","S06","S07","S08","all"],default="all")
    args = ap.parse_args()
    meta, raw, y, train, val, test = inventory()
    nodes, scene = load_encoded(raw)
    OUT.mkdir(exist_ok=True)
    (OUT/"splits.json").write_text(json.dumps(meta,indent=1))
    (OUT/"annotation_audit.json").write_text(json.dumps(audit_annotations(),indent=2))
    density = np.array([m["initial_density"] for m in meta])
    dense_cut = float(np.quantile(density[train],.75))
    for s in (["S01","S06","S07","S08"] if args.scenario=="all" else [args.scenario]):
        tr, va = restricted_split(s,y,meta,train,val)
        print(s, "train / validation", len(tr),len(va), flush=True)
        model, selection = fit_models(nodes,scene,y,tr,va)
        selection.update(scenario=s,density_cut=dense_cut,train_count=len(tr),train_positive=int(y[tr].sum()),
                         val_count=len(va),val_positive=int(y[va].sum()))
        model["scenario"] = s
        tmp = OUT / f"{s}.joblib.tmp"
        joblib.dump(model,tmp,compress=3)
        tmp.replace(OUT/f"{s}.joblib")
        (OUT/f"{s}_selection.json").write_text(json.dumps(selection,indent=2))
        print(s,"locked",selection["weights"],flush=True)


if __name__ == "__main__":
    main()
