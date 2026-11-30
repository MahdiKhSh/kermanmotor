"""Fit and calibrate causal GPU models on the official DAD training partition."""
import argparse
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from anticipation import (AnticipationDetector, VisualFold, describe, kernel, prefix_head,
                          resolve_device, standardize)
from dataset import OUT, inventory, load_encoded
from features import FPS, PRE, perturb
from metrics import accuracy_cut, bootstrap, metrics, recall_mean_tta, thresholds
from prepare_visual import open_visual_memmap
from gpu_models import teacher_geometry


def feature_bank(raw, visual, indices, device):
    bank = None
    for start in range(0, len(indices), 6):
        ids = indices[start:start+6]
        boxes = torch.as_tensor(raw[ids], device=device).float()
        vis = None if visual is None else torch.as_tensor(visual[ids], device=device)
        feats = describe(boxes, vis)
        if bank is None:
            bank = torch.empty(len(indices), *feats.shape[1:], device=device, dtype=torch.float16)
        bank[start:start+len(ids)] = feats
    return bank


RIDGES = (.1, 1., 8., 64.)
TARGETS = ("clip", "anchored")


def train_head(bank, labels, indices, center, scale):
    """Train a shared nonlinear prefix classifier with frame and clip supervision."""
    torch.manual_seed(903)
    device = bank.device
    x = standardize(bank[indices, 4::5].float(), center, scale)
    similarity = (x * x[:, -1:]).sum(-1).clamp(0, 1)
    x *= x.shape[-1] ** .5
    y = torch.as_tensor(labels[indices], device=device, dtype=torch.float32)
    target = y[:, None] * (.25 + .75 * similarity)
    head = prefix_head(x.shape[-1]).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=.0006, weight_decay=.04)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=24)
    for _ in range(24):
        for ids in torch.randperm(len(indices), device=device).split(64):
            logits = head(x[ids]).squeeze(-1)
            peaks = logits.topk(3, dim=1).values.mean(1)
            risk = logits.sigmoid()
            future = F.mse_loss(risk[:, :-1], risk[:, 1:].detach())
            decline = F.relu(risk[:, :-3] - risk[:, 3:] - .03)
            trend = (decline * y[ids, None]).mean()
            loss = (.55 * F.binary_cross_entropy_with_logits(logits, target[ids])
                    + .45 * F.binary_cross_entropy_with_logits(peaks, y[ids])
                    + .2 * future + .1 * trend)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
    return head.eval()


def fit(bank, labels, indices, configs):
    """Fit a Nyström kernel ridge head using landmarks from this fold only."""
    device = bank.device
    idx = torch.as_tensor(indices, device=device)
    sampled = bank[idx, 4::5].float()
    center = sampled.mean((0, 1))
    scale = sampled.std((0, 1)).clamp_min(.008)
    x = standardize(sampled, center, scale)
    # Two reproducible landmarks per training clip cover both early and late prefixes.
    rng = torch.Generator().manual_seed(621)
    steps = torch.stack([torch.randint(0, 9, (len(idx),), generator=rng),
                         torch.randint(9, 18, (len(idx),), generator=rng)], dim=1).to(device)
    anchors = x[torch.arange(len(idx), device=device)[:, None], steps].flatten(0, 1)
    anchors = anchors.half().float()  # fit with the same landmark precision used in the checkpoint
    k = kernel(x.flatten(0, 1), anchors)
    k_mean = k.mean(0)
    k -= k_mean
    # The last pre-impact representation is a training-only proxy for the collision anchor.
    # Positive prefixes receive stronger targets when their scene resembles that anchor.
    similarity = (x * x[:, -1:]).sum(-1).clamp(0, 1)
    y = torch.as_tensor(labels[indices], device=device, dtype=torch.float32)[:, None]
    target = torch.stack([y.expand_as(similarity), y * (.25 + .75 * similarity)], -1).flatten(0, 1)
    target_mean = target.mean(0)
    gram = k.T @ k
    rhs = k.T @ (target - target_mean)
    penalty = kernel(anchors, anchors)
    penalty.diagonal().add_(.001)
    solutions = {}
    for ridge in sorted({r for r, _ in configs}):
        system = gram + ridge * penalty
        system.diagonal().add_(.01)
        coef = torch.linalg.solve(system.double(), rhs.double()).float()
        bias = target_mean - k_mean @ coef
        for i, name in enumerate(TARGETS):
            if (ridge, name) in configs:
                solutions[ridge, name] = (coef[:, i].contiguous(), float(bias[i]))
    distance = (((sampled - center) / scale).clamp(-10, 10) ** 2).mean(-1)
    return center, scale, anchors, solutions, float(torch.quantile(distance, .975))


@torch.inference_mode()
def fold_scores(bank, indices, fitted, head):
    center, scale, anchors, solutions, _ = fitted
    coef = torch.stack([c for c, _ in solutions.values()], dim=1)
    bias = coef.new_tensor([b for _, b in solutions.values()])
    curves, neural = [], []
    for ids in np.array_split(indices, max(1, (len(indices) + 23) // 24)):
        x = standardize(bank[ids].float(), center, scale)
        curves.append((kernel(x, anchors) @ coef + bias).cpu().numpy())
        neural.append(head(x * x.shape[-1] ** .5).squeeze(-1).sigmoid().cpu().numpy())
    return dict(zip(solutions, np.concatenate(curves).transpose(2, 0, 1), strict=True)), np.concatenate(neural)


def select_score(y, curve):
    peak = curve.max(1)
    acc = ((peak >= accuracy_cut(y, curve)) == y).mean()
    return (.40 * average_precision_score(y, peak) + .25 * acc
            + .20 * roc_auc_score(y, peak) + .15 * average_precision_score(y, curve[:, :70].max(1)))


def atomic_save(path, writer):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as f:
        tmp = Path(f.name)
    try:
        writer(tmp)
        for attempt in range(9):
            try:
                os.replace(tmp, path)
                break
            except PermissionError as exc:
                if getattr(exc, "winerror", None) not in (5, 32) or attempt == 8:
                    raise
                time.sleep(min(.1 * 2 ** attempt, 2))
    finally:
        tmp.unlink(missing_ok=True)


def load_teachers():
    files = [OUT / "gpu_checkpoints" / f"latte_fold{i}.pt" for i in range(5)]
    if not all(p.is_file() for p in files):
        checkpoint = OUT / "anticipation_visual.pt"
        if checkpoint.is_file():
            name = torch.load(checkpoint, weights_only=True, map_location="cpu").get("teacher_file")
            if name:
                return torch.load(checkpoint.with_name(name), weights_only=True, map_location="cpu")
        raise FileNotFoundError("Train the five visual folds with python train_gpu.py --archs latte --folds 5")
    specs = []
    for i, path in enumerate(files):
        ck = torch.load(path, weights_only=False, map_location="cpu")
        if ck["fold"] != i or ck["arch"] != "latte":
            raise ValueError(f"Unexpected visual fold in {path}")
        specs.append(dict(node_dim=ck["node_dim"], mu=torch.as_tensor(ck["mu"]),
                          sd=torch.as_tensor(ck["sd"]), state_dict={k: v.half() if v.is_floating_point() else v
                          for k, v in ck["state_dict"].items()}))
    return specs


@torch.inference_mode()
def predict_heldout_teacher(spec, raw, visual, indices, device):
    model = VisualFold(spec).to(device).eval()
    curves = []
    for start in range(0, len(indices), 6):
        ids = indices[start:start+6]
        boxes = torch.as_tensor(raw[ids], device=device).float()
        vis = torch.as_tensor(visual[ids], device=device)
        curves.append(model(vis, *teacher_geometry(boxes)).cpu().numpy())
    return np.concatenate(curves)


def train_mode(mode, raw, y, meta, train, test, device):
    visual = open_visual_memmap() if mode == "visual" else None
    print(f"{mode}: encoding pre-impact observations on {device}", flush=True)
    bank = feature_bank(raw, visual, train, device)
    train_y = y[train]
    groups = [f"{y[i]}-{(int(meta[i]['clip_id']) - 1) // 20}" for i in train]
    configs = [(r, t) for r in RIDGES for t in TARGETS]
    oof = {c: np.empty((len(train), PRE), dtype=np.float32) for c in configs}
    neural_oof = np.empty_like(next(iter(oof.values())))
    teachers = load_teachers() if mode == "visual" else []
    teacher_scene = load_encoded(raw)[1] if teachers else None
    teacher_oof = np.empty_like(neural_oof) if teachers else None
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=34)
    for fold, (tr, va) in enumerate(cv.split(train, y[train], groups)):
        fitted = fit(bank, train_y, tr, configs)
        head = train_head(bank, train_y, tr, fitted[0], fitted[1])
        curves, heldout_neural = fold_scores(bank, va, fitted, head)
        neural_oof[va] = heldout_neural
        for c, curve in curves.items():
            oof[c][va] = curve
        if teachers:
            # Legacy checkpoints predate split manifests. Their normalization moments
            # identify the exact training rows used by train_gpu.train_one_fold.
            spec = teachers[fold]
            obs = teacher_scene[train[tr], ::5, :len(spec["mu"])]
            if not (np.allclose(spec["mu"].numpy(), obs.mean((0, 1)), atol=1e-6)
                    and np.allclose(spec["sd"].numpy(), obs.std((0, 1)).clip(.025), atol=1e-6)):
                raise ValueError(f"Visual fold {fold} normalization does not match its training split")
            teacher_oof[va] = predict_heldout_teacher(teachers[fold], raw, visual, train[va], device)
        print(f"{mode}: finished fold {fold + 1}/5", flush=True)
    scores = {c: select_score(y[train], oof[c]) for c in configs}
    best = max(scores, key=scores.get)
    blends = {w: (1 - w) * oof[best] + w * neural_oof for w in (0., .25, .5, .75, 1.)}
    blend_scores = {w: select_score(y[train], c) for w, c in blends.items()}
    weight = max(blend_scores, key=blend_scores.get)
    curve = blends[weight]
    teacher_weight = 0.
    teacher_scores = {}
    if teachers:
        teacher_oof = np.clip(teacher_oof, 1e-5, 1 - 1e-5)
        teacher_logit = np.log(teacher_oof / (1 - teacher_oof))
        slope = float(curve.std() / max(teacher_logit.std(), 1e-5))
        offset = float(curve.mean() - slope * teacher_logit.mean())
        scaled_teachers = slope * teacher_logit + offset
        teacher_scores = {w: select_score(y[train], (1 - w) * curve + w * scaled_teachers)
                          for w in (0., .25, .5, .75, 1.)}
        teacher_weight = max(teacher_scores, key=teacher_scores.get)
        curve = (1 - teacher_weight) * curve + teacher_weight * scaled_teachers
    cal = LogisticRegression(C=20).fit(curve.max(1)[:, None], y[train])
    a, b = float(cal.coef_[0, 0]), float(cal.intercept_[0])
    calibrated = expit(a * curve.astype(np.float64) + b)
    f1, strict = thresholds(y[train], calibrated)
    acc = accuracy_cut(y[train], calibrated)
    all_rows = np.arange(len(train))
    center, scale, anchors, solutions, ood_cut = fit(bank, train_y, all_rows, [best])
    coef, bias = solutions[best]
    package = dict(visual=visual is not None, center=center.cpu(), scale=scale.cpu(),
                   coef=coef.cpu(), anchors=anchors.half().cpu(), bias=bias, cal=[a, b],
                   f1_cut=f1, acc_cut=acc, strict_cut=strict, ood_cut=ood_cut, neural_weight=weight)
    if weight:
        head = train_head(bank, train_y, all_rows, center, scale)
        package["head"] = {k: v.detach().cpu() for k, v in head.state_dict().items()}
    if teacher_weight:
        digest = hashlib.sha256()
        for spec in teachers:
            for tensor in [spec["mu"], spec["sd"], *spec["state_dict"].values()]:
                digest.update(tensor.contiguous().numpy().tobytes())
        teacher_file = OUT / f"visual_folds_{digest.hexdigest()[:12]}.pt"
        if not teacher_file.is_file():
            atomic_save(teacher_file, lambda tmp: torch.save(teachers, tmp))
        package.update(teacher_weight=teacher_weight, teacher_scale=[slope, offset], teacher_file=teacher_file.name)
    path = OUT / f"anticipation_{mode}.pt"
    atomic_save(path, lambda tmp: torch.save(package, tmp))
    del bank
    detector = AnticipationDetector.load(path, str(device))
    # Evaluate the reloaded production path, with the same raw-to-feature conversion as the CLI.
    chunks = []
    for start in range(0, len(test), 6):
        ids = test[start:start+6]
        chunks.append(detector.batch(raw[ids], None if visual is None else visual[ids])["probability"])
    risk = np.concatenate(chunks)
    report = dict(mode=mode, device=str(device), hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                  train_clips=len(train), folds=5, ridge=best[0], target=best[1], f1_cut=f1,
                  neural_weight=weight, blend_scores=blend_scores, teacher_weight=teacher_weight,
                  teacher_blend_scores=teacher_scores,
                  acc_cut=acc, strict_cut=strict, oof=metrics(y[train], calibrated, f1),
                  candidates={f"{r}/{t}": float(s) for (r, t), s in scores.items()},
                  S01=metrics(y[test], risk, f1), S01_accuracy_point=metrics(y[test], risk, acc),
                  S01_low_far=metrics(y[test], risk, strict))
    report["S01"]["bootstrap_95"] = bootstrap(y[test], risk, f1, [f"{y[i]}-{meta[i]['clip_id']}" for i in test])
    report["S01"]["recall_integrated_mtta_s"] = recall_mean_tta(y[test], risk)
    report["S10"] = {str(s): metrics(y[test], risk[:, :PRE - int(s * FPS) + 1], f1)
                     for s in (.5, 1., 1.5, 2., 3., 4.)}
    if mode == "numeric":
        for scenario in ("S02", "S03", "S04", "S05", "S09"):
            rng = np.random.default_rng(418)
            changed = np.stack([perturb(raw[i], scenario, rng) for i in test])
            pred = detector.batch(changed)["probability"]
            if scenario == "S04":
                np.testing.assert_allclose(pred, risk, atol=1e-6, rtol=0)
            report[scenario] = metrics(y[test], pred, f1)
    atomic_save(path.with_suffix(".json"), lambda tmp: tmp.write_text(json.dumps(report, indent=2, allow_nan=False)))
    print(f"{mode}: OOF AP={report['oof']['ap']:.4f}, test AP={report['S01']['ap']:.4f}, "
          f"accuracy={report['S01_accuracy_point']['accuracy']:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["numeric", "visual", "both"], default="numeric")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = parser.parse_args()
    device = resolve_device(args.device)
    meta, raw, labels, tr, va, test = inventory()
    train = np.sort(np.concatenate([tr, va]))
    OUT.mkdir(exist_ok=True)
    for mode in (("numeric", "visual") if args.mode == "both" else [args.mode]):
        train_mode(mode, raw, labels, meta, train, test, device)


if __name__ == "__main__":
    main()
