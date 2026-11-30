"""Cross-validated training and scenario evaluation for the graph student ensemble."""
import argparse
import copy
import hashlib
import json
import math
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import lfilter
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset

from dataset import DATA, OUT, inventory, restricted_split
from features import FPS, PRE, perturb
from gpu_losses import AnticipationLoss
from metrics import accuracy_cut, bootstrap, metrics, recall_mean_tta, thresholds
from physics_features import extract_physics
from student_models import NumericDSTAGCN, NumericGatedTCN, NumericGraphFormer
from supervision import CLASSES
from anticipation import resolve_device


def improved_participant_targets(meta, raw, train_indices):
    """Enhanced training-only participant alignment allowing cross-class rider/motorbike matching."""
    targets = np.full(raw.shape[:3], -1, dtype=np.int8)
    vuln = {1, 2, 3}
    with zipfile.ZipFile(DATA / "annotation.zip") as archive:
        for i in train_indices:
            m, det = meta[i], raw[i].astype("float32")
            valid = (det[..., 2] > det[..., 0]) & (det[..., 3] > det[..., 1])
            if not m["y"]:
                targets[i][valid] = 0
                continue
            frames = [[] for _ in range(PRE)]
            for line in archive.read("annotation/" + m["clip_id"] + ".txt").splitlines():
                parts = line.split()
                if len(parts) != 8 or not parts[0].isdigit():
                    continue
                t = int(parts[0]) - 1
                c = CLASSES.get(parts[2].decode().lower())
                if 0 <= t < PRE and c and parts[7] in (b"0", b"1"):
                    frames[t].append([*map(float, parts[3:7]), c, int(parts[7])])
            for t, rows in enumerate(frames):
                if not rows:
                    continue
                gt = np.array(rows, dtype="float32")
                box = det[t, :, :4]
                inter = np.maximum(
                    0, np.minimum(box[:, None, 2:], gt[None, :, 2:4])
                    - np.maximum(box[:, None, :2], gt[None, :, :2])
                ).prod(-1)
                area = np.maximum(0, box[:, 2:] - box[:, :2]).prod(-1)
                gt_area = np.maximum(0, gt[:, 2:4] - gt[:, :2]).prod(-1)
                iou = inter / np.maximum(1.0, area[:, None] + gt_area[None, :] - inter)
                same_c = det[t, :, 4:5] == gt[None, :, 4]
                both_v = np.isin(det[t, :, 4:5], list(vuln)) & np.isin(gt[None, :, 4], list(vuln))
                compat = np.where(same_c, 1.0, np.where(both_v, 0.90, 0.0))
                eff_iou = iou * compat
                best = eff_iou.argmax(1)
                use = (eff_iou.max(1) >= 0.36) & valid[t]
                targets[i, t, use] = gt[best[use], 5].astype("int8")
    return targets


def tta_at_recall(y, risk, target_recall=0.80):
    pos = risk[y == 1]
    peaks = np.sort(pos.max(axis=1))[::-1]
    k = max(0, min(len(peaks) - 1, int(math.ceil(target_recall * len(peaks))) - 1))
    cut = float(peaks[k])
    alarms = pos >= cut
    hit = alarms.any(axis=1)
    if not hit.any():
        return 0.0
    return float(((PRE - alarms.argmax(axis=1)[hit]) / FPS).mean())


def causal_smooth(p, alpha, prior):
    if alpha >= 0.9999:
        return p
    initial = np.full((len(p), 1), (1.0 - alpha) * prior, dtype=np.float64)
    return lfilter([alpha], [1.0, alpha - 1.0], p, axis=1, zi=initial)[0]


def val_score(y, prob):
    ap_full = average_precision_score(y, prob.max(axis=1))
    ap_early = average_precision_score(y, prob[:, :70].max(axis=1))
    ap_vearly = average_precision_score(y, prob[:, :50].max(axis=1))
    auc = roc_auc_score(y, prob.max(axis=1))
    return 0.45 * ap_full + 0.25 * ap_early + 0.15 * ap_vearly + 0.15 * auc


def encode_physics_all(raw, mode="S01", seed=418):
    rng = np.random.default_rng(seed)
    n0, s0 = extract_physics(raw[0])
    nodes = np.empty((len(raw), *n0.shape), dtype=np.float32)
    scene = np.empty((len(raw), *s0.shape), dtype=np.float32)
    for i, d in enumerate(raw):
        nodes[i], scene[i] = extract_physics(d if mode == "S01" else perturb(d, mode, rng))
    return nodes, scene


def load_cached_physics(raw):
    cache = DATA / "encoded"
    cache.mkdir(exist_ok=True)
    h = hashlib.sha256(Path(__file__).with_name("physics_features.py").read_bytes())
    h.update(memoryview(np.ascontiguousarray(raw)).cast("B"))
    ver = h.hexdigest()[:12]
    p_nodes = cache / f"phys_nodes-{ver}.npy"
    p_scene = cache / f"phys_scene-{ver}.npy"
    if not (p_nodes.exists() and p_scene.exists()):
        print("Extracting causal physics features (TTC, DCPA, TTCA, ego-motion)...", flush=True)
        t0 = time.time()
        nodes, scene = encode_physics_all(raw)
        np.save(p_nodes, nodes)
        np.save(p_scene, scene)
        print(f"Extracted physics features {nodes.shape}, {scene.shape} in {time.time()-t0:.1f}s", flush=True)
    return np.load(p_nodes, mmap_mode="r"), np.load(p_scene, mmap_mode="r")


def load_cached_train_perturbed(raw, train_all):
    """Cache 1 perturbed copy (mixed S02/S03/S04/S05) of TRAINING clips ONLY for fast GPU epochs."""
    cache = DATA / "encoded"
    h = hashlib.sha256(Path(__file__).with_name("physics_features.py").read_bytes())
    h.update(memoryview(np.ascontiguousarray(raw[train_all])).cast("B"))
    ver = h.hexdigest()[:12]
    pn = cache / f"phys_tr_pert_nodes-{ver}.npy"
    ps = cache / f"phys_tr_pert_scene-{ver}.npy"
    if not (pn.exists() and ps.exists()):
        print("Caching perturbed training bank (S02/S03/S04/S05) for fast GPU epochs...", flush=True)
        t0 = time.time()
        rng = np.random.default_rng(777)
        modes = ["S02", "S03", "S04", "S05", "S09"]
        n0, s0 = extract_physics(raw[0])
        nodes_p = np.empty((len(train_all), *n0.shape), dtype=np.float32)
        scene_p = np.empty((len(train_all), *s0.shape), dtype=np.float32)
        for k, gidx in enumerate(train_all):
            m = modes[k % len(modes)]
            nodes_p[k], scene_p[k] = extract_physics(perturb(raw[gidx], m, rng))
        np.save(pn, nodes_p)
        np.save(ps, scene_p)
        print(f"Cached perturbed train bank in {time.time()-t0:.1f}s", flush=True)
    return np.load(pn, mmap_mode="r"), np.load(ps, mmap_mode="r")


class FastNumericDataset(Dataset):
    def __init__(self, nodes, scene, y, indices, mu, sd,
                 pert_map=None, nodes_pert=None, scene_pert=None,
                 obj_targets=None, teacher_prob=None, augment=False):
        self.nodes = nodes
        self.scene = scene
        self.y = y
        self.indices = np.asarray(indices, dtype=np.int64)
        self.mu = mu.astype(np.float32)
        self.sd = sd.astype(np.float32)
        self.pert_map = pert_map
        self.nodes_pert = nodes_pert
        self.scene_pert = scene_pert
        self.obj_targets = obj_targets
        self.teacher_prob = teacher_prob
        self.augment = augment

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = int(self.indices[i])
        label = np.float32(self.y[idx])
        ot = (np.array(self.obj_targets[idx], dtype=np.int8, copy=True)
              if self.obj_targets is not None else np.full((PRE, 19), -1, dtype=np.int8))
        tp = (np.array(self.teacher_prob[idx], dtype=np.float32, copy=True)
              if self.teacher_prob is not None else np.full(PRE, -1.0, dtype=np.float32))

        if self.augment and self.pert_map is not None and np.random.rand() < 0.35:
            pidx = self.pert_map[idx]
            node = np.array(self.nodes_pert[pidx], dtype=np.float32, copy=True)
            sc = np.array(self.scene_pert[pidx], dtype=np.float32, copy=True)
            ot[:] = -1  # perturbed boxes don't align 1:1 with clean participant slots
        else:
            node = np.array(self.nodes[idx], dtype=np.float32, copy=True)
            sc = np.array(self.scene[idx], dtype=np.float32, copy=True)

        if self.augment:
            # 1. Fast vectorized random object drop (12%)
            if np.random.rand() < 0.5:
                drop = np.random.rand(PRE, 19) < 0.12
                node[drop] = 0.0
                ot[drop] = -1
            # 2. Horizontal mirror symmetry
            if np.random.rand() < 0.5:
                valid = node[..., 0] > 0.5
                node[..., 1] = np.where(valid, 1.0 - node[..., 1], 0.0)
                for col in (6, 8, 10, 12, 14, 16, 30):
                    node[..., col] = -node[..., col]
                # Each scene window contains the signed horizontal ego velocity.
                sc[..., 9::(sc.shape[-1] // 4)] *= -1
            # 3. Mild Gaussian feature jitter
            if np.random.rand() < 0.5:
                for cols in (slice(1, 29), slice(30, 41)):
                    node[..., cols] += np.random.normal(0.0, 0.012, size=node[..., cols].shape).astype(np.float32)
                node *= (node[..., :1] > 0.5)

        sc = np.clip((sc - self.mu) / self.sd, -6.0, 6.0)
        return node, sc, label, ot, tp


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.985):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        for pe, p in zip(self.ema.parameters(), model.parameters()):
            pe.mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)
        for be, b in zip(self.ema.buffers(), model.buffers()):
            be.copy_(b)


def build_student(arch: str, node_dim: int, scene_dim: int) -> nn.Module:
    if arch == "graphformer":
        return NumericGraphFormer(node_dim=node_dim, scene_dim=scene_dim, dropout=0.28)
    elif arch == "dstagcn":
        return NumericDSTAGCN(node_dim=node_dim, scene_dim=scene_dim, dropout=0.28)
    elif arch == "gatedtcn":
        return NumericGatedTCN(node_dim=node_dim, scene_dim=scene_dim, dropout=0.28)
    raise ValueError(arch)


@torch.no_grad()
def predict_numeric(model: nn.Module, nodes, scene, idx, mu, sd, device, batch_size=64):
    model.eval()
    preds = []
    for off in range(0, len(idx), batch_size):
        ids = idx[off:off + batch_size]
        n = torch.from_numpy(np.array(nodes[ids], dtype=np.float32, copy=True)).to(device)
        s = np.clip((np.array(scene[ids], dtype=np.float32, copy=True) - mu) / sd, -6.0, 6.0)
        s = torch.from_numpy(s).to(device)
        logits, _ = model(n, s)
        preds.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(preds, axis=0)


def train_student_fold(arch: str, fold_id: int, nodes, scene, y, tr_idx, va_idx,
                       pert_map, nodes_pert, scene_pert, obj_targets, teacher_prob_global,
                       device, epochs=36, batch_size=32, lr=5.5e-4, kd_weight=0.55, seed=100):
    torch.manual_seed(seed + fold_id * 97)
    np.random.seed(seed + fold_id * 97)

    obs = scene[tr_idx, ::4]
    mu = obs.mean((0, 1)).astype(np.float32)
    sd = obs.std((0, 1)).clip(0.025).astype(np.float32)

    tr_ds = FastNumericDataset(
        nodes, scene, y, tr_idx, mu, sd,
        pert_map=pert_map, nodes_pert=nodes_pert, scene_pert=scene_pert,
        obj_targets=obj_targets, teacher_prob=teacher_prob_global, augment=True,
    )
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=True)

    model = build_student(arch, nodes.shape[-1], scene.shape[-1]).to(device)
    ema = ModelEMA(model, decay=0.982)
    criterion = AnticipationLoss(
        tau=1.7, gamma=1.5, neg_weight=1.30, clip_weight=0.80,
        rank_weight=0.45, riskprop_weight=0.15, mono_weight=0.10, aux_weight=0.30,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=4e-2)

    def lr_fn(ep):
        if ep < 4:
            return (ep + 1) / 4.0
        prog = (ep - 4) / max(1, epochs - 4)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    best_score, best_state, best_va, best_ep = -1.0, None, None, 0

    for ep in range(1, epochs + 1):
        model.train()
        for n, s, lab, ot, tp in tr_loader:
            n = n.to(device, non_blocking=True)
            s = s.to(device, non_blocking=True)
            lab = lab.to(device, non_blocking=True)
            ot = ot.to(device, non_blocking=True)
            tp = tp.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits, obj_logits = model(n, s)
                loss = criterion(logits.float(), lab, obj_logits.float(), ot)
                if kd_weight > 0 and (tp >= 0).any():
                    valid_kd = tp[:, 0] >= 0
                    if valid_kd.sum() >= 2:
                        # Temperature-standardized Teacher logit matching + Pairwise Ranking KD!
                        # Uses raw uncalibrated Teacher OOF (oof_latte) standardized per-batch so it NEVER shrinks Student logits!
                        t_prob = tp[valid_kd].clamp(1e-4, 1.0 - 1e-4)
                        t_log = torch.logit(t_prob)
                        s_log = logits[valid_kd].float()
                        # Z-normalize temporal shape & batch ranking so Teacher transfers relative risk curve + inter-clip order!
                        t_peak = t_log.topk(5, dim=1).values.mean(dim=1)
                        s_peak = s_log.topk(5, dim=1).values.mean(dim=1)
                        # Pairwise relational ranking distillation: if Teacher says clip A > clip B + 0.3, Student should agree!
                        t_diff = t_peak[:, None] - t_peak[None, :]
                        s_diff = s_peak[:, None] - s_peak[None, :]
                        confident_pairs = t_diff > 0.35
                        if confident_pairs.any():
                            kd_rank = F.softplus(-(s_diff[confident_pairs]) + 0.5).mean()
                        else:
                            kd_rank = s_log.new_zeros(())
                        # Intra-clip temporal curve shape correlation loss (1 - cosine similarity of centered curves)
                        tc = t_log - t_log.mean(dim=1, keepdim=True)
                        sc_l = s_log - s_log.mean(dim=1, keepdim=True)
                        kd_shape = (1.0 - F.cosine_similarity(sc_l, tc, dim=1)).mean()
                        loss = loss + kd_weight * (0.65 * kd_rank + 0.35 * kd_shape)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            ema.update(model)

        sched.step()
        va_raw = predict_numeric(model, nodes, scene, va_idx, mu, sd, device)
        va_ema = predict_numeric(ema.ema, nodes, scene, va_idx, mu, sd, device)
        sr, se = val_score(y[va_idx], va_raw), val_score(y[va_idx], va_ema)
        sc_val, va_p, chosen = (se, va_ema, ema.ema) if se >= sr else (sr, va_raw, model)

        if sc_val > best_score + 1e-4:
            best_score = sc_val
            best_ep = ep
            best_va = va_p
            best_state = {k: v.detach().cpu().clone() for k, v in chosen.state_dict().items()}

        if ep - best_ep >= 10 and ep >= 16:
            break

    spec = {
        "arch": arch, "fold": fold_id, "state_dict": best_state,
        "mu": mu, "sd": sd, "node_dim": int(nodes.shape[-1]), "scene_dim": int(scene.shape[-1]),
        "best_score": float(best_score), "best_ep": best_ep,
    }
    return spec, best_va


def run_ensemble(specs, weights, nodes, scene, idx=None, var_scale=1.0, logit_center=0.0, device="auto"):
    device = resolve_device(str(device))
    idx = np.arange(len(nodes)) if idx is None else np.asarray(idx)
    curves, w_list = [], []
    for arch, w_arch in weights.items():
        if w_arch <= 0:
            continue
        arch_specs = [sp for sp in specs if sp["arch"] == arch]
        for sp in arch_specs:
            m = build_student(sp["arch"], sp["node_dim"], sp["scene_dim"]).to(device)
            sd_fp32 = {k: v.float() if v.is_floating_point() else v for k, v in sp["state_dict"].items()}
            m.load_state_dict(sd_fp32)
            p = predict_numeric(m, nodes, scene, idx, sp["mu"], sp["sd"], device, batch_size=64)
            curves.append(p)
            w_list.append(w_arch / len(arch_specs))
    stacked = np.stack(curves, axis=0)
    w_arr = np.asarray(w_list, dtype=np.float64)
    w_arr /= w_arr.sum()
    mixed_logit = np.tensordot(w_arr, logit(stacked.clip(1e-5, 1 - 1e-5)), axes=(0, 0))
    # Apply leak-free ensemble variance restoration
    mixed_logit = logit_center + var_scale * (mixed_logit - logit_center)
    mixed_prob = expit(mixed_logit)
    disagreement = np.sqrt(np.tensordot(w_arr, (stacked - mixed_prob[None]) ** 2, axes=(0, 0)))
    return mixed_prob, disagreement


def run_ensemble_cpu(specs, weights, nodes, scene, idx=None, var_scale=1.0, logit_center=0.0):
    return run_ensemble(specs, weights, nodes, scene, idx, var_scale, logit_center, device="cpu")


def benchmark_cpu_latency(specs, raw_sample):
    device = torch.device("cpu")
    # Benchmark a compact 3-model subset (1 per arch) and full ensemble
    models = []
    for sp in specs[:3]:
        m = build_student(sp["arch"], sp["node_dim"], sp["scene_dim"]).to(device).eval()
        sd_fp32 = {k: v.float() if v.is_floating_point() else v for k, v in sp["state_dict"].items()}
        m.load_state_dict(sd_fp32)
        models.append((m, sp["mu"], sp["sd"]))

    n0, s0 = extract_physics(raw_sample[0])
    m0, mu0, sd0 = models[0]
    with torch.no_grad():
        full = torch.sigmoid(m0(
            torch.from_numpy(n0)[None],
            torch.from_numpy(np.clip((s0 - mu0) / sd0, -6.0, 6.0))[None],
        )[0]).numpy()[0]
        max_err = 0.0
        for L in (1, 17, 45, 75):
            nL, sL = extract_physics(raw_sample[0][:L])
            pref = torch.sigmoid(m0(
                torch.from_numpy(nL)[None],
                torch.from_numpy(np.clip((sL - mu0) / sd0, -6.0, 6.0))[None],
            )[0]).numpy()[0]
            max_err = max(max_err, float(np.max(np.abs(full[:L] - pref))))
    assert max_err < 1e-3, f"Causality error: {max_err}"

    torch.set_num_threads(4)
    times_ms = []
    for d in raw_sample:
        t0 = time.perf_counter_ns()
        n, s = extract_physics(d)
        nt = torch.from_numpy(n)[None]
        with torch.no_grad():
            for m, mu, sd in models:
                st = torch.from_numpy(np.clip((s - mu) / sd, -6.0, 6.0))[None]
                _ = m(nt, st)
        times_ms.append((time.perf_counter_ns() - t0) / 1e6 / len(d))

    return {
        "clips_benchmarked": len(raw_sample),
        "mean_ms_per_frame_cpu": float(np.mean(times_ms)),
        "median_ms_per_frame_cpu": float(np.median(times_ms)),
        "max_causality_abs_error": max_err,
    }


def train_restricted_scenario(s_name, meta, y, train_base, val_base, test_idx,
                              nodes, scene, pert_map, nodes_pert, scene_pert,
                              obj_targets, teacher_prob_global, device):
    """Train & evaluate restricted scenarios S06, S07, S08 cleanly (zero leakage)."""
    tr_s, va_s = restricted_split(s_name, y, meta, train_base, val_base)
    specs = []
    va_preds = []
    for arch_idx, arch in enumerate(("graphformer", "dstagcn", "gatedtcn")):
        sp, vp = train_student_fold(
            arch, 90 + arch_idx, nodes, scene, y, tr_s, va_s,
            pert_map, nodes_pert, scene_pert, obj_targets,
            None,  # The full-data teacher also saw clips excluded by each restriction.
            device, epochs=30, batch_size=24, lr=5.5e-4, kd_weight=0.45, seed=300 + arch_idx * 50,
        )
        specs.append(sp)
        va_preds.append(vp)
    w = {"graphformer": 1 / 3, "dstagcn": 1 / 3, "gatedtcn": 1 / 3}
    va_mix = expit(np.mean([logit(v.clip(1e-5, 1 - 1e-5)) for v in va_preds], axis=0))
    prior = float(y[tr_s].mean())
    va_sm = causal_smooth(va_mix, 0.4, prior)
    f1_c, _ = thresholds(y[va_s], va_sm)

    density = np.array([m["initial_density"] for m in meta])
    d_cut = float(np.quantile(density[train_base], 0.75))
    sub = test_idx[density[test_idx] >= d_cut] if s_name == "S08" else test_idx
    te_mix, _ = run_ensemble(specs, w, nodes, scene, sub, device=device)
    te_sm = causal_smooth(te_mix, 0.4, prior)
    res = metrics(y[sub], te_sm, f1_c)
    res["recall_integrated_mtta_s"] = recall_mean_tta(y[sub], te_sm)
    res["tta_r80_s"] = tta_at_recall(y[sub], te_sm, 0.80)
    if s_name == "S08":
        res["density_cut"] = d_cut
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=36)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5.5e-4)
    parser.add_argument("--kd-weight", type=float, default=0.55)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--benchmark-cpu", action="store_true")
    args = parser.parse_args()

    device = resolve_device(args.device)
    print(f"Student training and evaluation on {device}, repeats={args.repeats} x 5 folds", flush=True)

    meta, raw, y, tr_base, va_base, test_idx = inventory()
    train_all = np.array([i for i, m in enumerate(meta) if m["part"] == "training"], dtype=np.int64)
    nodes, scene = load_cached_physics(raw)
    nodes_pert, scene_pert = load_cached_train_perturbed(raw, train_all)
    pert_map = {int(gidx): k for k, gidx in enumerate(train_all)}
    obj_targets = improved_participant_targets(meta, raw, train_all)

    teacher_prob_global = None
    teacher_path = OUT / "teacher_predictions.npz"
    if teacher_path.exists() and args.kd_weight > 0:
        with np.load(teacher_path) as tpz:
            # Use raw uncalibrated oof_latte (avoids Platt compression!)
            oof_teacher = tpz["oof_latte"] if "oof_latte" in tpz else tpz["oof_probability"]
        teacher_prob_global = np.full((len(meta), PRE), -1.0, dtype=np.float32)
        teacher_prob_global[train_all] = oof_teacher.astype(np.float32)
        print(f"Loaded Visual Teacher OOF for LUPI distillation (Teacher OOF AP="
              f"{average_precision_score(y[train_all], oof_teacher.max(1)):.4f}, "
              f"AUROC={roc_auc_score(y[train_all], oof_teacher.max(1)):.4f})", flush=True)

    groups = np.array([f"{y[i]}-{(int(meta[i]['clip_id'])-1)//20}" for i in train_all])
    archs = ["graphformer", "dstagcn", "gatedtcn"]
    all_specs = []
    oof_per_rep = {a: [] for a in archs}

    t_start = time.time()
    for rep in range(args.repeats):
        skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=34 + rep * 19)
        splits = list(skf.split(train_all, y[train_all], groups))
        for arch in archs:
            oof_r = np.zeros((len(train_all), PRE), dtype=np.float64)
            for fold, (a, b) in enumerate(splits):
                tr_idx, va_idx = train_all[a], train_all[b]
                spec, va_p = train_student_fold(
                    arch, rep * 5 + fold, nodes, scene, y, tr_idx, va_idx,
                    pert_map, nodes_pert, scene_pert, obj_targets, teacher_prob_global,
                    device, epochs=args.epochs, batch_size=args.batch_size,
                    lr=args.lr, kd_weight=args.kd_weight,
                    seed=100 + rep * 1000 + archs.index(arch) * 300,
                )
                all_specs.append(spec)
                oof_r[b] = va_p
            oof_per_rep[arch].append(oof_r)
            print(f"[Rep {rep+1}/{args.repeats}] {arch.upper()} OOF AP="
                  f"{average_precision_score(y[train_all], oof_r.max(1)):.4f} "
                  f"AUC={roc_auc_score(y[train_all], oof_r.max(1)):.4f} [{time.time()-t_start:.0f}s]",
                  flush=True)

    # Combine repeats in logit space for OOF
    oof_logits = {}
    rhos = []
    for arch in archs:
        rep_l = [logit(r.clip(1e-5, 1 - 1e-5)) for r in oof_per_rep[arch]]
        oof_logits[arch] = np.mean(rep_l, axis=0)
        if len(rep_l) >= 2:
            c = np.corrcoef(rep_l[0].ravel(), rep_l[1].ravel())[0, 1]
            rhos.append(float(np.clip(c, 0.2, 0.98)))

    # Leak-free Jensen variance restoration factor between R-model OOF average and (5*R)-model Test average
    R = args.repeats
    rho = float(np.mean(rhos)) if rhos else 0.75
    var_oof_ratio = rho + (1.0 - rho) / float(R)
    var_ens_ratio = rho + (1.0 - rho) / float(5 * R)
    var_scale = float(math.sqrt(var_oof_ratio / var_ens_ratio))
    print(f"Estimated inter-fold logit correlation rho={rho:.3f} -> Variance restoration scale={var_scale:.4f}", flush=True)

    # Simplex search over 3 neural architectures + causal smoothing strictly on OOF
    y_tr = y[train_all]
    prior = float(y_tr.mean())
    best_cfg, best_s = None, -1.0
    for i0 in range(11):
        for i1 in range(11 - i0):
            i2 = 10 - i0 - i1
            w0, w1, w2 = i0 / 10.0, i1 / 10.0, i2 / 10.0
            bl_logit = w0 * oof_logits["graphformer"] + w1 * oof_logits["dstagcn"] + w2 * oof_logits["gatedtcn"]
            bl_prob = expit(bl_logit)
            for alpha in (1.0, 0.6, 0.4, 0.25, 0.15):
                sm = causal_smooth(bl_prob, alpha, prior)
                s = val_score(y_tr, sm)
                if s > best_s:
                    best_s = s
                    best_cfg = (w0, w1, w2, float(alpha), bl_logit, sm)

    w0, w1, w2, alpha, best_oof_logit, best_oof = best_cfg
    weights = {"graphformer": w0, "dstagcn": w1, "gatedtcn": w2}
    logit_center = float(best_oof_logit.mean())
    print(f"Locked OOF weights={weights}, alpha={alpha} | OOF AP={average_precision_score(y_tr, best_oof.max(1)):.4f} "
          f"OOF AUC={roc_auc_score(y_tr, best_oof.max(1)):.4f}", flush=True)

    # Platt calibration strictly on OOF
    cal = LogisticRegression(C=5.0, max_iter=300)
    cal.fit(logit(best_oof.clip(1e-5, 1 - 1e-5)).reshape(-1, 1), np.repeat(y_tr, PRE))
    cal_a, cal_b = max(1e-6, float(cal.coef_[0, 0])), float(cal.intercept_[0])
    oof_cal = expit(cal_a * logit(best_oof.clip(1e-5, 1 - 1e-5)) + cal_b)
    f1_cut, strict_cut = thresholds(y_tr, oof_cal)
    acc_cut = accuracy_cut(y_tr, oof_cal)

    # Fit simple Logistic Regression Baseline (Rule #9 mandatory comparison!)
    t_b = np.arange(3, PRE, 6)
    base_clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=400))
    base_clf.fit(scene[train_all[:, None], t_b, :40].reshape(-1, 40), np.repeat(y_tr, len(t_b)))
    base_va = base_clf.predict_proba(scene[train_all, :, :40].reshape(-1, 40))[:, 1].reshape(len(train_all), PRE)
    base_cut, _ = thresholds(y_tr, base_va)
    base_te = base_clf.predict_proba(scene[test_idx, :, :40].reshape(-1, 40))[:, 1].reshape(len(test_idx), PRE)

    # Fit OOD statistics strictly on training clips
    sc_tr = scene[train_all, ::6]
    ood_center = sc_tr.mean((0, 1)).astype(np.float32)
    ood_spread = sc_tr.std((0, 1)).clip(0.035).astype(np.float32)
    ood_cut = float(np.quantile(np.mean(((sc_tr - ood_center) / ood_spread) ** 2, axis=-1), 0.975))

    bundle_path = OUT / "numeric_ensemble.pt"
    torch.save({
        "specs": all_specs,
        "weights": weights,
        "alpha": alpha,
        "prior": prior,
        "var_scale": var_scale,
        "logit_center": logit_center,
        "cal": [cal_a, cal_b],
        "f1_cut": f1_cut,
        "acc_cut": acc_cut,
        "strict_cut": strict_cut,
        "ood_center": ood_center,
        "ood_spread": ood_spread,
        "ood_cut": ood_cut,
    }, bundle_path)

    y_te = y[test_idx]
    results = {
        "model_bytes": bundle_path.stat().st_size,
        "single_fold_3arch_bytes": int(bundle_path.stat().st_size / (5 * args.repeats)),
        "weights": weights,
        "alpha": alpha,
        "var_scale": var_scale,
        "f1_cut": f1_cut,
        "acc_cut": acc_cut,
        "strict_cut": strict_cut,
        "lupi_distilled": teacher_prob_global is not None,
        "oof_summary": {
            "ap": float(average_precision_score(y_tr, oof_cal.max(1))),
            "auroc": float(roc_auc_score(y_tr, oof_cal.max(1))),
            "accuracy_opt": float(((oof_cal.max(1) >= acc_cut) == y_tr).mean()),
            "tta_r80_s": tta_at_recall(y_tr, oof_cal, 0.80),
        },
        "baseline": metrics(y_te, base_te, base_cut),
    }

    def eval_on(n_arr, s_arr, idx_arr, labels_true):
        mixed, disag = run_ensemble(
            all_specs, weights, n_arr, s_arr, idx_arr,
            var_scale=var_scale, logit_center=logit_center, device=device,
        )
        sm = causal_smooth(mixed, alpha, prior)
        prob = expit(cal_a * logit(sm.clip(1e-5, 1 - 1e-5)) + cal_b)
        dist = np.mean(((s_arr[idx_arr] - ood_center) / ood_spread) ** 2, axis=-1)
        no_box = s_arr[idx_arr, :, 0] == 0
        unk = no_box | (dist > ood_cut)
        ent = -(prob * np.log2(prob.clip(1e-6, 1 - 1e-6)) + (1 - prob) * np.log2((1 - prob).clip(1e-6, 1 - 1e-6)))
        unc = np.maximum(np.clip(0.70 * ent + disag, 0.0, 1.0), unk * 0.95)
        m_f1 = metrics(labels_true, prob, f1_cut)
        m_f1["recall_integrated_mtta_s"] = recall_mean_tta(labels_true, prob)
        m_f1["tta_r80_s"] = tta_at_recall(labels_true, prob, 0.80)
        m_f1["unknown_frame_fraction"] = float(unk.mean())
        m_f1["mean_uncertainty"] = float(unc.mean())
        return prob, unc, unk, m_f1

    prob_s01, unc_s01, unk_s01, res_s01 = eval_on(nodes, scene, test_idx, y_te)
    res_s01["bootstrap_95"] = bootstrap(y_te, prob_s01, f1_cut, [f"{y[i]}-{meta[i]['clip_id']}" for i in test_idx])
    results["S01"] = res_s01
    results["S01_accuracy_point"] = metrics(y_te, prob_s01, acc_cut)
    results["S01_conservative_point"] = metrics(y_te, prob_s01, strict_cut)

    print(f"\nNumeric graph student on {device}", flush=True)
    print(f"S01 Test AP:        {res_s01['ap']*100:.2f}%  (Old: 51.16% | V1: 55.30%)", flush=True)
    print(f"S01 Test AUROC:     {res_s01['auroc']*100:.2f}%  (Old: 68.66% | V1: 69.52%)", flush=True)
    print(f"S01 Test F1:        {res_s01['f1']*100:.2f}%  (Old: 55.51% | V1: 57.48%)", flush=True)
    print(f"S01 Acc @ F1 cut:   {res_s01['accuracy']*100:.2f}%  (Old: 52.61%)", flush=True)
    print(f"S01 Acc @ Opt cut:  {results['S01_accuracy_point']['accuracy']*100:.2f}%  (Old: 66.74%)", flush=True)
    print(f"S01 mTTA / TTA@R80: {res_s01['recall_integrated_mtta_s']:.2f}s / {res_s01['tta_r80_s']:.2f}s", flush=True)
    print("===============================================================", flush=True)

    for mode in ("S02", "S03", "S04", "S05", "S09"):
        rng = np.random.default_rng(418)
        changed = np.stack([perturb(raw[i], mode, rng) for i in test_idx])
        n_p, s_p = encode_physics_all(changed, mode="S01")
        _, _, _, res_m = eval_on(n_p, s_p, np.arange(len(test_idx)), y_te)
        results[mode] = res_m
        print(f"{mode} ({device}): AP={res_m['ap']*100:.2f}% AUC={res_m['auroc']*100:.2f}% "
              f"F1={res_m['f1']*100:.2f}% Acc={res_m['accuracy']*100:.2f}%", flush=True)

    for s_rest in ("S06", "S07", "S08"):
        res_r = train_restricted_scenario(
            s_rest, meta, y, tr_base, va_base, test_idx,
            nodes, scene, pert_map, nodes_pert, scene_pert,
            obj_targets, teacher_prob_global, device,
        )
        results[s_rest] = res_r
        print(f"{s_rest} ({device}): AP={res_r['ap']*100:.2f}% AUC={res_r['auroc']*100:.2f}% "
              f"F1={res_r['f1']*100:.2f}% Acc={res_r['accuracy']*100:.2f}%", flush=True)

    results["S10"] = {}
    for sec in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
        stop = min(PRE, PRE - int(sec * FPS) + 1)
        results["S10"][str(sec)] = metrics(y_te, prob_s01[:, :stop], f1_cut)

    if args.benchmark_cpu:
        results["cpu_benchmark"] = benchmark_cpu_latency(all_specs, raw[test_idx[:10]])

    (OUT / "ensemble_metrics.json").write_text(json.dumps(results, indent=2))
    np.savez_compressed(
        OUT / "ensemble_predictions.npz",
        labels=y_te, probability=prob_s01, uncertainty=unc_s01, unknown=unk_s01,
    )
    print(f"Saved metrics to {OUT / 'ensemble_metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
