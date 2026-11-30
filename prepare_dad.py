"""Fetch numeric DAD detections, clip labels and IDs from the authors' ZIP distribution.

Source: https://github.com/smallcorgi/Anticipating-Accidents
Split documentation: https://aliensunmin.github.io/project/dashcam/
The selected arrays do not contain image appearance features. A full local
features.zip is also supported with --archive.
"""
import argparse
import hashlib
import io
import struct
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests


URL = "https://drive.usercontent.google.com/download"
PARAMS = dict(id="1xJJD01oZWfHcvsauHWAak2t1fy5OUgAM", export="download", confirm="t")
TOTAL_BYTES = 7011648558
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def fetch_range(start, end):
    for attempt in range(5):
        try:
            response = requests.get(URL, params=PARAMS, headers={"Range": f"bytes={start}-{end}"},
                                    timeout=(15, 90), stream=True)
            with response:
                response.raise_for_status()
                expected = f"bytes {start}-{end}/{TOTAL_BYTES}"
                if response.headers.get("Content-Range") != expected:
                    raise IOError(f"Range request refused or archive changed: {response.status_code}")
                data = response.content
            if len(data) != end - start + 1:
                raise IOError("Incomplete HTTP range")
            return data
        except (requests.RequestException, IOError):
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


class ArchiveTail(io.BytesIO):
    """Expose a ZIP central directory at its absolute position within the archive."""
    def __init__(self, data):
        super().__init__(data)
        self.offset = TOTAL_BYTES - len(data)

    def tell(self):
        return super().tell() + self.offset

    def seek(self, offset, whence=0):
        return super().seek(offset - self.offset if whence == 0 else offset, whence) + self.offset


def inner_member(block, name):
    # Each requested NPY is a stored inner ZIP entry. Verify its payload CRC.
    marker = name.encode() + b".npy"
    pos = block.find(marker) - 30
    if pos < 0 or block[pos:pos+4] != b"PK\x03\x04":
        raise ValueError(f"Missing {name}")
    method, = struct.unpack_from("<H", block, pos+8)
    crc, size, _, name_len, extra_len = struct.unpack_from("<IIIHH", block, pos+14)
    start = pos + 30 + name_len + extra_len
    payload = block[start:start+size]
    if method != 0 or len(payload) != size or zlib.crc32(payload) != crc:
        raise ValueError(f"Invalid CRC or storage type for {name}")
    return np.load(io.BytesIO(payload), allow_pickle=False)


def recover_ids(tail):
    # The tiny ID member follows a 156 MiB appearance tensor. Resume raw DEFLATE
    # at a block boundary and accept only a complete CRC-verified inner NPY.
    dictionary = bytes(32768)
    for shift in range(8):
        aligned = tail
        if shift:
            aligned = bytes((a >> shift | b << (8-shift)) & 255 for a, b in zip(tail, tail[1:]))
            aligned += bytes([tail[-1] >> shift])
        for pos in range(len(aligned)-4, -1, -1):
            if aligned[pos] & 7 not in (2, 3, 4, 5):
                continue
            try:
                decoder = zlib.decompressobj(-15, zdict=dictionary)
                block = decoder.decompress(aligned[pos:], 2_000_000)
                if decoder.eof and b"ID.npy" in block and b"PK\x05\x06" in block:
                    return inner_member(block, "ID")
            except (ValueError, zlib.error):
                continue
    raise ValueError("No complete ID member in compressed suffix")


def read_remote(info):
    pos = info.header_offset
    head = fetch_range(pos, pos + 262143)
    name_len, extra_len = struct.unpack_from("<HH", head, 26)
    start = 30 + name_len + extra_len
    end = pos + start + info.compress_size - 1
    plain = zlib.decompressobj(-15).decompress(head[start:], 1_000_000)
    try:
        det = inner_member(plain, "det")
        label = inner_member(plain, "labels")
        ids = recover_ids(fetch_range(end-65535, end))
        return det, label, ids
    except ValueError:
        # A different compression layout still works via the ordinary ZIP reader.
        raw = zlib.decompress(fetch_range(pos + start, end), -15)
        if zlib.crc32(raw) != info.CRC:
            raise ValueError(f"Invalid ZIP entry {info.filename}")
        return read_local(raw)


def read_local(raw):
    with np.load(io.BytesIO(raw), allow_pickle=False) as batch:
        return batch["det"], batch["labels"], batch["ID"]


def prepare(archive=None, workers=6):
    DATA.mkdir(exist_ok=True)
    annotation = DATA / "annotation.zip"
    digest = "54854c8769d31aec628bfa03fb73059c837d681eaa6d1d8d03150945e8a3b33b"
    if not annotation.exists():
        r = requests.get(URL, params=dict(id="1Um7-mqgXCiEGsCsw2tq7uvPZm5SZIYrX",export="download",confirm="t"),timeout=60)
        r.raise_for_status()
        if hashlib.sha256(r.content).hexdigest() != digest:
            raise ValueError("Unexpected annotation archive")
        tmp = annotation.with_suffix(".tmp")
        tmp.write_bytes(r.content)
        tmp.replace(annotation)
    if hashlib.sha256(annotation.read_bytes()).hexdigest() != digest:
        raise ValueError("Annotation checksum mismatch")
    outer = zipfile.ZipFile(archive or ArchiveTail(fetch_range(TOTAL_BYTES-131072, TOTAL_BYTES-1)))
    with outer:
        entries = sorted((i for i in outer.infolist() if i.filename.endswith(".npz")), key=lambda i: i.filename)
        def save(info):
            target = DATA / "batches" / Path(info.filename).relative_to("features")
            if target.exists():
                return
            det, labels, ids = read_local(outer.read(info)) if archive else read_remote(info)
            if det.shape != (len(ids), 100, 19, 6) or labels.shape != (len(ids), 2):
                raise ValueError(f"Unexpected batch shape {info.filename}")
            if not np.all((labels == 0) | (labels == 1)) or not np.all(labels.sum(axis=1) == 1):
                raise ValueError("Expected one-hot clip labels")
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(".tmp")
            with tmp.open("wb") as out:
                np.savez_compressed(out, det=det, labels=labels[:, 1].astype("int8"), ids=ids.astype("U"))
            tmp.replace(target)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, _ in enumerate(pool.map(save, entries), 1):
                if i % 20 == 0 or i == len(entries):
                    print(f"{i}/{len(entries)} checked", flush=True)
    if len(entries) != 174:
        raise ValueError(f"Expected 174 published batches, found {len(entries)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Optional full official features.zip on disk")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    prepare(args.archive, args.workers)
