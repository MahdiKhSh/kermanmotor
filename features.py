"""Causal geometry and pairwise motion features. Inputs contain no supervision or clip ID."""
import numpy as np
from scipy.signal import lfilter

FPS = 20
PRE = 90  # published DAD collision window starts at zero-based frame 90
SCALE = np.array([1280, 720, 1280, 720], dtype=np.float32)


def trailing_mean(x, length):
    c = np.concatenate([np.zeros_like(x[:1]), np.cumsum(x, axis=0)], axis=0)
    idx = np.arange(len(x))
    return (c[idx+1] - c[np.maximum(0, idx+1-length)]) / np.minimum(idx+1, length)[:, None]


def geometry(det):
    """Return per-object and per-scene features for each prefix of one clip."""
    det = np.asarray(det, dtype=np.float32)
    if det.ndim != 3 or det.shape[-1] != 6 or not len(det) or not det.shape[1]:
        raise ValueError("Expected [time, objects, x1/y1/x2/y2/class/track] with padding")
    b = np.clip(np.nan_to_num(det[..., :4] / SCALE), 0, 1)
    wh = np.maximum(0, b[..., 2:] - b[..., :2])
    ok = (wh > 0).all(axis=-1)
    xy = (b[..., 2:] + b[..., :2]) * .5
    cls = np.nan_to_num(det[..., 4], nan=-1)
    area = wh.prod(axis=-1)
    n = ok.sum(1).clip(1)
    # Match geometry at a fixed lag. Tracker numbering is never encoded.
    lag = 4
    prev = np.maximum(np.arange(len(b))-lag, 0)
    elapsed = np.maximum(np.arange(len(b))-prev, 1)[:, None, None] / FPS
    delta = xy[:, :, None] - xy[prev, None, :]
    size_diff = np.abs(wh[:, :, None] - wh[prev, None, :]).sum(-1)
    dist = np.linalg.norm(delta, axis=-1)
    cost = dist + .45 * size_diff + .2 * (cls[:, :, None] != cls[prev, None, :])
    cost += (~ok[prev, None, :]) * 10
    match = cost.argmin(-1)
    t = prev[:, None]
    matched = (cost.min(-1) < .17) & ok & (np.arange(len(b))[:, None] >= lag)
    velocity = np.clip((xy - xy[t, match]) / elapsed, -2, 2) * matched[..., None]
    growth = np.clip(np.log((area + .0001)/(area[t, match]+.0001))/elapsed[..., 0], -5, 5)*matched
    # Symmetric object graph. The nearest valid neighbour provides local context.
    rel = xy[:, :, None] - xy[:, None, :]
    d = np.linalg.norm(rel, axis=-1)
    valid_pair = ok[:, :, None] & ok[:, None, :] & ~np.eye(ok.shape[1], dtype=bool)[None]
    d_mask = np.where(valid_pair, d, 2)
    j = d_mask.argmin(-1)
    ii = np.arange(len(b))[:, None]
    has_neighbor = valid_pair.any(-1)
    rel_xy = (xy - xy[ii, j]) * has_neighbor[..., None]
    rel_v = velocity - velocity[ii, j]
    approach = -(rel_xy * rel_v).sum(-1) / np.maximum(.02, np.linalg.norm(rel_xy, axis=-1))
    approach *= matched & matched[ii, j] & has_neighbor
    overlap_wh = (np.minimum(b[:, :, None, 2:], b[:, None, :, 2:]) -
                  np.maximum(b[:, :, None, :2], b[:, None, :, :2])).clip(0)
    inter = overlap_wh.prod(-1)
    iou = inter / np.maximum(area[:, :, None] + area[:, None, :] - inter, 1e-8)
    overlap = (iou*valid_pair).max(-1)
    center = 1 - np.abs(xy[..., 0] - .5)*2
    classes = np.stack([cls == k for k in range(1, 6)], axis=-1)
    node = np.concatenate([ok[..., None], xy, wh, np.sqrt(area)[..., None], velocity,
                           growth[..., None]/5, matched[..., None], center[..., None],
                           b[..., 3:4], rel_xy, (d_mask.min(-1)*has_neighbor)[..., None],
                           approach[..., None], overlap[..., None], classes], axis=-1)
    node = (node * ok[..., None]).astype('float32')
    motion = np.abs(velocity).sum(-1)
    central_area = np.sqrt(area)*center
    close_pair = np.where(valid_pair, np.exp(-8*d), 0).max(-1)
    obs = np.stack([area**.5, central_area, b[...,3], center, np.abs(velocity[...,0]),
                    np.abs(velocity[...,1]), motion, growth.clip(0)/5, (-growth).clip(0)/5,
                    close_pair, overlap, approach.clip(0), np.abs(rel_xy[...,0]),
                    matched, (xy[...,0] < .35), (xy[...,0] > .65)], axis=-1)*ok[..., None]
    scene = [ok.sum(1)[:, None]/19, (classes*ok[..., None]).sum(1)/19,
             obs.sum(1)/n[:, None], obs.max(1)]
    for relevance in (central_area, motion*np.sqrt(area), close_pair*(.1+approach.clip(0))):
        best = np.where(ok, relevance, -1).argmax(1)
        scene.append(node[np.arange(len(b)), best, 1:17])
    scene = np.concatenate(scene, axis=1).astype('float32')
    history = np.concatenate([scene, trailing_mean(scene, 8), trailing_mean(scene, 32),
                              trailing_mean(scene, 90)], axis=1).astype('float32')
    return node, history


def perturb(det, mode, rng):
    det = det.copy()
    if mode in {"S02", "S09"}:
        det[rng.random(det.shape[:2]) < .30] = 0
    if mode in {"S03", "S09"}:
        # Perturb corners in proportion to box size; keep padding untouched.
        wh = np.maximum(0, det[..., 2:4].astype('float32') - det[..., :2])
        det[..., :4] += (.08*rng.standard_normal(det[..., :4].shape)*np.tile(wh, (1,1,2))).astype(det.dtype)
    if mode in {"S04", "S09"}:
        det[..., 5] = rng.integers(0, 1000, det.shape[:2])
    if mode in {"S05", "S09"}:
        start = rng.integers(0, max(1, min(len(det), PRE)-12+1))
        det[start:start+12] = 0
    return det
