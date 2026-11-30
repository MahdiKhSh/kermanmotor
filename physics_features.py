"""Causal multi-lag kinematics and pairwise interaction features from 2D boxes."""
import numpy as np

from features import FPS, PRE, SCALE, trailing_mean


def _match_lag(xy, wh, area, asp, cls, ok, lag):
    T, N = ok.shape
    prev = np.maximum(np.arange(T) - lag, 0)
    elapsed = np.maximum(np.arange(T) - prev, 1)[:, None, None] / float(FPS)
    delta = xy[:, :, None] - xy[prev, None, :]
    size_diff = np.abs(wh[:, :, None] - wh[prev, None, :]).sum(-1)
    dist = np.linalg.norm(delta, axis=-1)
    cost = dist + 0.45 * size_diff + 0.18 * (cls[:, :, None] != cls[prev, None, :])
    cost += (~ok[prev, None, :]) * 10.0
    match = cost.argmin(-1)
    t = prev[:, None]
    # Generous enough to keep fast approaching vehicles while rejecting false cross-screen jumps
    thresh = 0.18 + 0.032 * lag
    matched = (cost.min(-1) < thresh) & ok & (np.arange(T)[:, None] >= lag)
    vel = np.clip((xy - xy[t, match]) / elapsed, -3.5, 3.5) * matched[..., None]
    grow = np.clip(
        np.log((area + 1e-4) / (area[t, match] + 1e-4)) / elapsed[..., 0], -7.0, 7.0
    ) * matched
    asp_rate = np.clip(
        np.log((asp + 1e-3) / (asp[t, match] + 1e-3)) / elapsed[..., 0], -6.0, 6.0
    ) * matched
    return vel, grow, asp_rate, matched


def extract_physics(det: np.ndarray):
    """Vectorized causal per-object [T, 19, 44] and per-scene [T, 184] physics features."""
    det = np.asarray(det, dtype=np.float32)
    T, N, _ = det.shape
    b = np.clip(np.nan_to_num(det[..., :4] / SCALE), 0.0, 1.0)
    wh = np.maximum(0.0, b[..., 2:] - b[..., :2])
    ok_raw = (wh > 0.0).all(axis=-1)
    cls_raw = np.nan_to_num(det[..., 4], nan=-1.0)

    # Causal blackout carry-forward (resilience to S05/S09 consecutive frame drops)
    b_eff = b.copy()
    wh_eff = wh.copy()
    ok = ok_raw.copy()
    cls = cls_raw.copy()
    blackout_age = np.zeros(T, dtype=np.float32)
    age = 0
    for t in range(T):
        if ok_raw[t].any():
            age = 0
        else:
            age += 1
            if t > 0 and age <= 15:
                b_eff[t] = b_eff[t - 1]
                wh_eff[t] = wh_eff[t - 1]
                ok[t] = ok[t - 1]
                cls[t] = cls[t - 1]
        blackout_age[t] = min(age, 20) / 20.0

    xy = (b_eff[..., 2:] + b_eff[..., :2]) * 0.5
    area = wh_eff.prod(axis=-1)
    sqrt_area = np.sqrt(area)
    asp = np.clip(wh_eff[..., 0] / np.maximum(wh_eff[..., 1], 0.01), 0.1, 8.0)
    n_valid = ok.sum(axis=1).clip(1).astype(np.float32)

    # Multi-lag geometry-matched kinematics (0.1s, 0.25s, 0.5s, 1.0s)
    v2, g2, ar2, m2 = _match_lag(xy, wh_eff, area, asp, cls, ok, lag=2)
    v5, g5, ar5, m5 = _match_lag(xy, wh_eff, area, asp, cls, ok, lag=5)
    v10, g10, _, m10 = _match_lag(xy, wh_eff, area, asp, cls, ok, lag=10)
    v20, g20, _, m20 = _match_lag(xy, wh_eff, area, asp, cls, ok, lag=20)

    accel = np.clip((v2 - v5) / 0.15, -5.0, 5.0) * (m2 & m5)[..., None]
    speed = np.linalg.norm(v5, axis=-1)
    accel_mag = np.linalg.norm(accel, axis=-1)

    # Heading swerve between 0.1s and 0.5s motion
    norm_p = np.linalg.norm(v2, axis=-1) * np.linalg.norm(v10, axis=-1)
    swerve = np.where(
        norm_p > 0.01,
        np.clip(1.0 - (v2 * v10).sum(axis=-1) / np.maximum(norm_p, 1e-5), 0.0, 2.0),
        0.0,
    ) * (m2 & m10)

    # Ego-motion proxy & relative velocity
    m5_sum = m5.sum(axis=1).clip(1)[:, None]
    ego_v = (v5 * m5[..., None]).sum(axis=1) / m5_sum
    ego_g = (g5 * m5).sum(axis=1) / m5_sum[:, 0]
    rel_v_ego = (v5 - ego_v[:, None, :]) * m5[..., None]
    rel_speed_ego = np.linalg.norm(rel_v_ego, axis=-1)
    vel_disp = np.sqrt(((rel_v_ego ** 2).sum(axis=-1) * m5).sum(axis=1) / m5_sum[:, 0])

    # Monocular inverse-TTC & ego-lane cut-in hazard
    center = np.clip(1.0 - np.abs(xy[..., 0] - 0.5) * 2.0, 0.0, 1.0)
    bottom_y = b_eff[..., 3]
    inv_ttc_ego = np.clip(g5, 0.0, 7.0) / 7.0
    ego_loom = inv_ttc_ego * sqrt_area * bottom_y
    toward_center = np.clip(-np.sign(xy[..., 0] - 0.5) * v5[..., 0], 0.0, 3.0) * m5
    cut_in = toward_center * bottom_y * (0.3 + center)

    # Pairwise 2D Closest Point of Approach (CPA)
    rel_xy = xy[:, :, None] - xy[:, None, :]
    dist = np.linalg.norm(rel_xy, axis=-1)
    valid_pair = ok[:, :, None] & ok[:, None, :] & ~np.eye(N, dtype=bool)[None]

    rel_v = v5[:, :, None] - v5[:, None, :]
    rel_v_sq = (rel_v * rel_v).sum(axis=-1)
    dot_rv = (rel_xy * rel_v).sum(axis=-1)
    both_m = valid_pair & m5[:, :, None] & m5[:, None, :]

    ttca = np.where(both_m & (rel_v_sq > 1e-4), np.clip(-dot_rv / (rel_v_sq + 1e-4), 0.0, 3.0), 3.0)
    dcpa = np.where(both_m, np.linalg.norm(rel_xy + rel_v * ttca[..., None], axis=-1), 2.0)
    closing = np.where(both_m, np.clip(-dot_rv / np.maximum(dist, 0.02), -3.5, 3.5), 0.0)
    cpa_risk = np.where(both_m, np.exp(-12.0 * dcpa) * np.exp(-1.0 * ttca), 0.0)
    prox = np.where(valid_pair, np.exp(-8.0 * dist), 0.0)

    ov_wh = (
        np.minimum(b_eff[:, :, None, 2:], b_eff[:, None, :, 2:])
        - np.maximum(b_eff[:, :, None, :2], b_eff[:, None, :, :2])
    ).clip(0.0)
    inter = ov_wh.prod(axis=-1)
    iou = np.where(valid_pair, inter / np.maximum(area[:, :, None] + area[:, None, :] - inter, 1e-8), 0.0)

    d_mask = np.where(valid_pair, dist, 2.0)
    j_near = d_mask.argmin(axis=-1)
    ii = np.arange(T)[:, None]
    has_nb = valid_pair.any(axis=-1)
    nb_rel_xy = (xy - xy[ii, j_near]) * has_nb[..., None]
    min_dist = d_mask.min(axis=-1) * has_nb
    max_iou = iou.max(axis=-1)
    max_prox = prox.max(axis=-1)
    max_closing = closing.max(axis=-1)
    max_cpa_risk = cpa_risk.max(axis=-1)
    min_dcpa = np.where(both_m.any(axis=-1), dcpa.min(axis=-1), 1.0)
    min_ttca = np.where(both_m.any(axis=-1), ttca.min(axis=-1) / 3.0, 1.0)

    slot_rank = np.broadcast_to((1.0 - np.arange(N, dtype=np.float32) / 18.0)[None, :], (T, N))
    abs_ar5 = np.abs(ar5) / 6.0
    classes = np.stack([cls == k for k in range(1, 6)], axis=-1).astype(np.float32)
    vulnerable = ((cls == 1) | (cls == 2) | (cls == 3)).astype(np.float32)

    # Keep 0=ok, 1:3=xy, 3:5=wh, 5=sqrt_area, 6:8=v5 aligned with compute_physics_edges
    # x-velocity/displacement columns for mirror flip: (6, 8, 10, 12, 14, 16, 30)
    node = np.concatenate([
        ok[..., None],            # 0
        xy,                       # 1:3
        wh_eff,                   # 3:5
        sqrt_area[..., None],     # 5
        v5,                       # 6:8
        v2,                       # 8:10
        v10,                      # 10:12
        v20,                      # 12:14
        accel,                    # 14:16
        rel_v_ego,                # 16:18
        (g5 / 7.0)[..., None],    # 18
        (g2 / 7.0)[..., None],    # 19
        (g10 / 7.0)[..., None],   # 20
        (g20 / 7.0)[..., None],   # 21
        abs_ar5[..., None],       # 22
        swerve[..., None],        # 23
        cut_in[..., None],        # 24
        inv_ttc_ego[..., None],   # 25
        ego_loom[..., None],      # 26
        speed[..., None],         # 27
        accel_mag[..., None],     # 28
        slot_rank[..., None],     # 29
        nb_rel_xy,                # 30:32
        min_dist[..., None],      # 32
        max_iou[..., None],       # 33
        max_prox[..., None],      # 34
        max_closing[..., None],   # 35
        max_cpa_risk[..., None],  # 36
        min_dcpa[..., None],      # 37
        min_ttca[..., None],      # 38
        center[..., None],        # 39
        bottom_y[..., None],      # 40
        vulnerable[..., None],    # 41
        m5[..., None],            # 42
        classes,                  # 43:48 -> 48 dims
    ], axis=-1)
    node = (node * ok[..., None]).astype(np.float32)

    obs = np.stack([
        sqrt_area, sqrt_area * center, bottom_y, center,
        speed, rel_speed_ego, accel_mag, inv_ttc_ego, ego_loom,
        cut_in, abs_ar5, swerve,
        max_prox, max_iou, np.clip(max_closing, 0.0, 3.5),
        max_cpa_risk, 1.0 - min_dcpa, 1.0 - min_ttca,
        vulnerable * max_cpa_risk, slot_rank * max_cpa_risk,
    ], axis=-1) * ok[..., None]

    obs_mean = obs.sum(axis=1) / n_valid[:, None]
    obs_max = obs.max(axis=1)
    top2_cpa = np.sort(max_cpa_risk, axis=1)[:, -2:].mean(axis=1, keepdims=True)
    top2_loom = np.sort(ego_loom, axis=1)[:, -2:].mean(axis=1, keepdims=True)
    top2_cutin = np.sort(cut_in, axis=1)[:, -2:].mean(axis=1, keepdims=True)

    scene_frame = np.concatenate([
        (ok_raw.sum(axis=1) / 19.0)[:, None],
        (ok.sum(axis=1) / 19.0)[:, None],
        blackout_age[:, None],
        vel_disp[:, None],
        (classes * ok[..., None]).sum(axis=1) / 19.0,
        ego_v,
        (ego_g / 7.0)[:, None],
        top2_cpa, top2_loom, top2_cutin,
        obs_mean,
        obs_max,
    ], axis=1).astype(np.float32)

    # Smooth causal multi-horizon trailing means (8, 24, 60 frames)
    m8 = trailing_mean(scene_frame, 8)
    m24 = trailing_mean(scene_frame, 24)
    m60 = trailing_mean(scene_frame, 60)
    scene_full = np.concatenate([scene_frame, m8, m24, m60], axis=1).astype(np.float32)
    return node, scene_full
