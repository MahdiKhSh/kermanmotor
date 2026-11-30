"""Unpack DAD visual appearance arrays from features.zip into a float16 memmap."""
import json
import time
import zipfile
from pathlib import Path
import io
import numpy as np

from dataset import inventory
from features import PRE
from prepare_dad import DATA

VIS_DIR = DATA / "visual"
VIS_MEMMAP = VIS_DIR / "vis_fp16.dat"
VIS_META = VIS_DIR / "meta.json"
ZIP_PATH = DATA / "features.zip"


def extract_visual_memmap(zip_path: Path = ZIP_PATH):
    if not zip_path.exists():
        raise FileNotFoundError(f"Missing {zip_path}")

    meta, raw, y, tr, va, te = inventory()
    n_clips = len(meta)
    shape = (n_clips, PRE, 20, 4096)
    VIS_DIR.mkdir(parents=True, exist_ok=True)

    if VIS_MEMMAP.exists() and VIS_META.exists():
        info = json.loads(VIS_META.read_text())
        if info.get("shape") == list(shape) and info.get("complete") is True:
            print(f"Visual memmap already complete: {VIS_MEMMAP} {shape}", flush=True)
            return

    # Map (part, batch_name, row) -> global clip index
    lookup = {}
    for idx, m in enumerate(meta):
        lookup[(m["part"], m["batch"], m["row"])] = idx

    tmp_path = VIS_MEMMAP.with_suffix(".tmp")
    mm = np.memmap(tmp_path, dtype=np.float16, mode="w+", shape=shape)

    t0 = time.time()
    filled = np.zeros(n_clips, dtype=bool)
    with zipfile.ZipFile(zip_path, "r") as zf:
        entries = sorted(
            (i for i in zf.infolist() if i.filename.endswith(".npz")),
            key=lambda i: i.filename,
        )
        assert len(entries) == 174, f"Expected 174 batches, found {len(entries)}"

        for b_idx, info in enumerate(entries, 1):
            rel = Path(info.filename).relative_to("features")
            part = rel.parts[0]  # 'training' or 'testing'
            batch_name = rel.name
            raw_bytes = zf.read(info)
            with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as npz:
                vis = npz["data"]      # (B, 100, 20, 4096) float32
                det = npz["det"]       # (B, 100, 19, 6)
                labels = npz["labels"] # (B, 2)
                ids = npz["ID"]        # (B,)

                for row in range(len(ids)):
                    gidx = lookup[(part, batch_name, row)]
                    cid = ids[row].decode() if isinstance(ids[row], (bytes, np.bytes_)) else str(ids[row])
                    assert cid == meta[gidx]["clip_id"], (
                        f"ID mismatch at {part}/{batch_name}[{row}]: {cid} vs {meta[gidx]['clip_id']}"
                    )
                    assert int(labels[row, 1]) == int(y[gidx]), "Label mismatch"
                    # Copy pre-impact frames (0..89) in float16
                    mm[gidx] = np.nan_to_num(vis[row, :PRE], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float16)
                    filled[gidx] = True

            if b_idx % 20 == 0 or b_idx == len(entries):
                mm.flush()
                dt = time.time() - t0
                print(f"[{b_idx:3d}/174] extracted ({filled.sum()}/{n_clips} clips) in {dt:.1f}s", flush=True)

    assert filled.all(), f"Missing {(~filled).sum()} clips!"
    mm.flush()
    del mm
    tmp_path.replace(VIS_MEMMAP)
    VIS_META.write_text(json.dumps({
        "shape": list(shape),
        "dtype": "float16",
        "n_clips": n_clips,
        "complete": True,
    }, indent=2))
    print(f"Done! Saved {VIS_MEMMAP} ({VIS_MEMMAP.stat().st_size / 1e9:.2f} GB) in {time.time() - t0:.1f}s", flush=True)


def open_visual_memmap():
    info = json.loads(VIS_META.read_text())
    return np.memmap(VIS_MEMMAP, dtype=np.float16, mode="r", shape=tuple(info["shape"]))


if __name__ == "__main__":
    extract_visual_memmap()
