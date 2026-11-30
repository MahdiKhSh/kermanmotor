from collections import Counter
from pathlib import Path
import hashlib
import json
import zipfile

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from features import PRE, geometry, perturb
from prepare_dad import DATA, ROOT

OUT = ROOT / "results"


def inventory():
    meta, raw = [], []
    for part, expected in (("training", 128), ("testing", 46)):
        files = sorted((DATA / "batches" / part).glob("batch_*.npz"))
        if len(files) != expected:
            raise RuntimeError(f"Expected {expected} {part} batches. Run prepare_dad.py.")
        for path in files:
            with np.load(path, allow_pickle=False) as batch:
                for row, (det, label, video) in enumerate(zip(batch["det"], batch["labels"], batch["ids"], strict=True)):
                    d = det[:PRE]
                    digest = hashlib.sha256(d.tobytes()).hexdigest()
                    visible = (d[..., 2] > d[..., 0]) & (d[..., 3] > d[..., 1])
                    meta.append(dict(part=part, batch=path.name, row=row, clip_id=str(video),
                                     y=int(label), sha256=digest, empty=not bool(visible.any()),
                                     initial_density=float(visible[:20].sum(1).mean())))
                    raw.append(d)
    # Group nearby source clip numbers within class into blocks for validation.
    # Source road/camera identity is unavailable. Never feed any ID to the model.
    train = np.array([i for i,m in enumerate(meta) if m["part"] == "training"])
    test = np.arange(len(train), len(meta))
    y = np.array([m["y"] for m in meta])
    train_hash = {meta[i]["sha256"] for i in train if not meta[i]["empty"]}
    test_hash = {meta[i]["sha256"] for i in test if not meta[i]["empty"]}
    if train_hash & test_hash:
        raise ValueError("Non-empty clip reused across official partitions")
    groups = np.array([f"{y[i]}-{(int(meta[i]['clip_id'])-1)//20}" for i in train])
    a, b = next(StratifiedGroupKFold(5, shuffle=True, random_state=34).split(train, y[train], groups))
    if {meta[i]["sha256"] for i in train[a] if not meta[i]["empty"]} & {meta[i]["sha256"] for i in train[b] if not meta[i]["empty"]}:
        raise ValueError("Non-empty clip reused across train and validation")
    for name, idx in (("train", train[a]), ("validation", train[b]), ("test", test)):
        for i in idx:
            meta[i]["split"] = name
    return meta, np.stack(raw), y, train[a], train[b], test


def encode(raw, mode="S01", seed=418):
    rng = np.random.default_rng(seed)
    first_nodes, first_scene = geometry(raw[0])
    nodes = np.empty((len(raw), *first_nodes.shape), dtype="float32")
    scene = np.empty((len(raw), *first_scene.shape), dtype="float32")
    for i, d in enumerate(raw):
        nodes[i], scene[i] = geometry(d if mode == "S01" else perturb(d, mode, rng))
    return nodes, scene


def restricted_split(s, y, meta, tr, va):
    """Apply the same train-only restriction to every architecture in a scenario."""
    rng = np.random.default_rng(302)
    if s=="S06":
        pos = tr[y[tr]==1]
        tr = np.sort(np.r_[tr[y[tr]==0],rng.choice(pos,len(pos)//2,replace=False)])
    elif s=="S07":
        tr = np.sort(np.concatenate([rng.choice(tr[y[tr]==k],(y[tr]==k).sum()//2,replace=False) for k in (0,1)]))
    elif s=="S08":
        density = np.array([m["initial_density"] for m in meta])
        cut = np.quantile(density[tr],.75)
        tr, va = tr[density[tr]<cut], va[density[va]<cut]
    return tr,va


def load_encoded(raw):
    cache = DATA / "encoded"
    cache.mkdir(exist_ok=True)
    identity = hashlib.sha256((ROOT/"features.py").read_bytes())
    identity.update(memoryview(np.ascontiguousarray(raw)).cast("B"))
    version = identity.hexdigest()[:12]
    targets = [cache/f"{key}-{version}.npy" for key in ("nodes", "scene")]
    if not all(p.exists() for p in targets):
        for path, arr in zip(targets, encode(raw)):
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as fp:
                np.save(fp, arr)
            tmp.replace(path)
    return tuple(np.load(p, mmap_mode="r") for p in targets)


def audit_annotations():
    path = DATA / "annotation.zip"
    if not path.exists():
        return {}
    with zipfile.ZipFile(path) as archive:
        counts = Counter()
        for name in archive.namelist():
            if not name.endswith(".txt"):
                continue
            values = {r.split()[-1].decode() for r in archive.read(name).splitlines() if r.strip()}
            counts[",".join(sorted(values))] += 1
    return dict(files=sum(counts.values()), row_flag_sets=dict(counts),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    meta, raw, y, a, b, t = inventory()
    OUT.mkdir(exist_ok=True)
    (OUT / "splits.json").write_text(json.dumps(meta, indent=1))
    print("Sequences / positives", [(len(s), int(y[s].sum())) for s in (a,b,t)], flush=True)
    print("Annotation audit", audit_annotations(), flush=True)
    print("Feature arrays", [x.shape for x in load_encoded(raw)], flush=True)
