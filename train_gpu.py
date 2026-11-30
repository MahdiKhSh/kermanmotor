"""Cross-validated training of the visual teacher network on DAD."""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.signal import lfilter
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset

from dataset import OUT, inventory, load_encoded
from features import FPS, PRE
from gpu_losses import AnticipationLoss
from gpu_models import DSTAGCN, LATTEGraphFormer
from metrics import accuracy_cut, bootstrap, metrics, recall_mean_tta, thresholds
from prepare_visual import open_visual_memmap
from supervision import participant_targets


def tta_at_recall(y, risk, target_recall=0.80):
    """Standard DAD TTA@R80 metric: mean Time-To-Accident at the threshold achieving target_recall."""
    pos = risk[y == 1]
    peaks = np.sort(pos.max(axis=1))[::-1]
    k = max(0, min(len(peaks) - 1, int(math.ceil(target_recall * len(peaks))) - 1))
    cut = float(peaks[k])
    alarms = pos >= cut
    hit = alarms.any(axis=1)
    if not hit.any():
        return 0.0
    lead = (PRE - alarms.argmax(axis=1)[hit]) / FPS
    return float(lead.mean())


def causal_smooth(p, alpha, prior):
    if alpha >= 0.9999:
        return p
    initial = np.full((len(p), 1), (1.0 - alpha) * prior, dtype=np.float64)
    return lfilter([alpha], [1.0, alpha - 1.0], p, axis=1, zi=initial)[0]


def val_score(y, prob):
    ap_full = average_precision_score(y, prob.max(axis=1))
    ap_early = average_precision_score(y, prob[:, :70].max(axis=1))
    auroc = roc_auc_score(y, prob.max(axis=1))
    return 0.55 * ap_full + 0.25 * ap_early + 0.20 * auroc


class DADVisualDataset(Dataset):
    def __init__(self, vis_mm, nodes, scene, y, indices, mu, sd, obj_targets=None, augment=False):
        self.vis_mm = vis_mm
        self.nodes = nodes
        self.scene = scene
        self.y = y
        self.indices = np.asarray(indices, dtype=np.int64)
        self.mu = mu.astype(np.float32)
        self.sd = sd.astype(np.float32)
        self.d_scene = len(self.mu)
        self.obj_targets = obj_targets
        self.augment = augment

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = int(self.indices[i])
        vis = np.array(self.vis_mm[idx], dtype=np.float16, copy=True)       # [90, 20, 4096] float16 (2x faster I/O!)
        node = np.array(self.nodes[idx], dtype=np.float32, copy=True)       # [90, 19, 22]
        sc = np.array(self.scene[idx, :, :self.d_scene], dtype=np.float32, copy=True)
        sc = np.clip((sc - self.mu) / self.sd, -6.0, 6.0)
        label = np.float32(self.y[idx])
        if self.obj_targets is not None:
            ot = np.array(self.obj_targets[idx], dtype=np.int8, copy=True)
        else:
            ot = np.full((PRE, 19), -1, dtype=np.int8)

        if self.augment:
            # 1. Random object dropout (10% of boxes)
            if np.random.rand() < 0.7:
                drop_mask = np.random.rand(PRE, 19) < 0.10
                node[drop_mask] = 0.0
                vis[:, 1:][drop_mask] = 0.0
                ot[drop_mask] = -1
            # 2. Random temporal prefix mask (0..8 early frames)
            if np.random.rand() < 0.35:
                k = np.random.randint(1, 9)
                vis[:k] = 0.0
                node[:k] = 0.0
                sc[:k] = 0.0
                ot[:k] = -1

        return vis, node, sc, label, ot


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.992):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        for p_ema, p in zip(self.ema.parameters(), model.parameters()):
            p_ema.mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)
        for b_ema, b in zip(self.ema.buffers(), model.buffers()):
            b_ema.copy_(b)


@torch.no_grad()
def predict_loader(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    preds = []
    for vis, node, sc, _, _ in loader:
        vis = vis.to(device, dtype=torch.bfloat16, non_blocking=True)
        node = node.to(device, non_blocking=True)
        sc = sc.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(vis, node, sc)
        preds.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(preds, axis=0)


def check_causality(model: nn.Module, vis_mm, nodes, scene, mu, sd, idx, device):
    model.eval()
    vis = torch.from_numpy(np.array(vis_mm[idx], dtype=np.float32, copy=True)).unsqueeze(0).to(device)
    node = torch.from_numpy(np.array(nodes[idx], dtype=np.float32, copy=True)).unsqueeze(0).to(device)
    sc = np.clip((np.array(scene[idx, :, :len(mu)], dtype=np.float32) - mu) / sd, -6.0, 6.0)
    sc = torch.from_numpy(sc).unsqueeze(0).to(device)
    with torch.no_grad():
        full_p = torch.sigmoid(model(vis, node, sc)[0]).cpu().numpy()[0]
        max_err = 0.0
        for L in (1, 15, 45, 75):
            pref_p = torch.sigmoid(model(vis[:, :L], node[:, :L], sc[:, :L])[0]).cpu().numpy()[0]
            max_err = max(max_err, float(np.max(np.abs(full_p[:L] - pref_p))))
    return max_err


def build_model(arch: str, node_dim: int, scene_dim: int) -> nn.Module:
    if arch == "latte":
        return LATTEGraphFormer(vis_dim=4096, node_dim=node_dim, scene_dim=scene_dim)
    elif arch == "dsta":
        return DSTAGCN(vis_dim=4096, node_dim=node_dim, scene_dim=scene_dim)
    raise ValueError(f"Unknown arch: {arch}")


def train_one_fold(arch: str, fold: int, tr_idx, va_idx, te_idx, vis_mm, nodes, scene, y,
                   obj_targets, device, epochs: int = 32, batch_size: int = 16, lr: float = 3.5e-4,
                   seed: int = 42, save_dir: Path = None):
    torch.manual_seed(seed + fold * 101)
    np.random.seed(seed + fold * 101)

    d_scene = scene.shape[-1] // 4
    obs = scene[tr_idx, ::5, :d_scene]
    mu = obs.mean((0, 1)).astype(np.float32)
    sd = obs.std((0, 1)).clip(0.025).astype(np.float32)

    tr_ds = DADVisualDataset(vis_mm, nodes, scene, y, tr_idx, mu, sd, obj_targets=obj_targets, augment=True)
    va_ds = DADVisualDataset(vis_mm, nodes, scene, y, va_idx, mu, sd, augment=False)
    te_ds = DADVisualDataset(vis_mm, nodes, scene, y, te_idx, mu, sd, augment=False)

    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=0,
                           pin_memory=True, drop_last=True)
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=0,
                           pin_memory=True)
    te_loader = DataLoader(te_ds, batch_size=batch_size, shuffle=False, num_workers=0,
                           pin_memory=True)

    # Reuse saved checkpoint if fold already completed
    ckpt_path = (save_dir / f"{arch}_fold{fold}.pt") if save_dir is not None else None
    if ckpt_path is not None and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        same_rows = (np.array_equal(ck.get("train_indices", tr_idx), tr_idx)
                     and np.array_equal(ck.get("validation_indices", va_idx), va_idx))
        if (same_rows and ck["arch"] == arch and ck["fold"] == fold
                and np.array_equal(ck["mu"], mu) and np.array_equal(ck["sd"], sd)):
            model = build_model(arch, nodes.shape[-1], d_scene).to(device)
            model.load_state_dict(ck["state_dict"])
            va_prob = predict_loader(model, va_loader, device)
            te_prob = predict_loader(model, te_loader, device)
            print(f"[{arch.upper()} F{fold}] Resumed checkpoint (best_score={ck['best_score']:.4f}@{ck['best_ep']})", flush=True)
            return va_prob, te_prob
        print(f"[{arch.upper()} F{fold}] Training split changed, fitting a new checkpoint", flush=True)

    model = build_model(arch, nodes.shape[-1], d_scene).to(device)
    ema = ModelEMA(model, decay=0.985)
    criterion = AnticipationLoss().to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2.5e-2)
    warmup_epochs = 3

    def lr_lambda(ep):
        if ep < warmup_epochs:
            return float(ep + 1) / float(warmup_epochs)
        progress = (ep - warmup_epochs) / max(1, epochs - warmup_epochs)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_score = -1.0
    best_state = None
    best_va_prob = None
    best_ep = 0
    patience = 6

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_steps = 0
        for vis, node, sc, label, ot in tr_loader:
            vis = vis.to(device, dtype=torch.bfloat16, non_blocking=True)
            node = node.to(device, non_blocking=True)
            sc = sc.to(device, non_blocking=True)
            label = label.to(device, non_blocking=True)
            ot = ot.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                risk_logits, obj_logits = model(vis, node, sc)
                loss = criterion(risk_logits.float(), label, obj_logits.float(), ot)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            optimizer.step()
            ema.update(model)

            total_loss += float(loss.item())
            n_steps += 1

        scheduler.step()

        # Evaluate both raw model and EMA model on validation
        va_raw = predict_loader(model, va_loader, device)
        va_ema = predict_loader(ema.ema, va_loader, device)
        s_raw = val_score(y[va_idx], va_raw)
        s_ema = val_score(y[va_idx], va_ema)
        if s_ema >= s_raw:
            score, va_prob, chosen = s_ema, va_ema, ema.ema
        else:
            score, va_prob, chosen = s_raw, va_raw, model

        ap = average_precision_score(y[va_idx], va_prob.max(axis=1))
        auc = roc_auc_score(y[va_idx], va_prob.max(axis=1))
        acc_c = accuracy_cut(y[va_idx], va_prob)
        acc = ((va_prob.max(axis=1) >= acc_c) == y[va_idx]).mean()

        if score > best_score + 1e-4:
            best_score = score
            best_ep = ep
            best_va_prob = va_prob
            best_state = {k: v.detach().cpu().clone() for k, v in chosen.state_dict().items()}

        if ep % 5 == 0 or ep == 1 or ep == best_ep:
            print(f"[{arch.upper()} F{fold}] ep {ep:02d}/{epochs} loss={total_loss/max(1,n_steps):.4f} "
                  f"val_AP={ap:.4f} val_AUC={auc:.4f} val_ACC={acc:.4f} score={score:.4f} "
                  f"(best={best_score:.4f}@{best_ep}) [{time.time()-t0:.0f}s]", flush=True)

        if ep - best_ep >= patience and ep >= 12:
            print(f"[{arch.upper()} F{fold}] Early stop at ep {ep} (best@{best_ep})", flush=True)
            break

    # Load best checkpoint & run test prediction
    model.load_state_dict(best_state)
    te_prob = predict_loader(model, te_loader, device)

    # Save fold checkpoint
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save({
            "arch": arch,
            "fold": fold,
            "train_indices": tr_idx,
            "validation_indices": va_idx,
            "state_dict": best_state,
            "mu": mu,
            "sd": sd,
            "node_dim": nodes.shape[-1],
            "scene_dim": d_scene,
            "best_score": best_score,
            "best_ep": best_ep,
        }, save_dir / f"{arch}_fold{fold}.pt")

    # Causality check on fold 0
    if fold == 0:
        err = check_causality(model, vis_mm, nodes, scene, mu, sd, va_idx[0], device)
        print(f"[{arch.upper()} F0] Causality max abs error = {err:.2e}", flush=True)
        assert err < 1e-3, f"Causality violation! {err}"

    return best_va_prob, te_prob


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3.5e-4)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--archs", nargs="+", default=["latte", "dsta"])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    meta, raw, y, _, _, test_idx = inventory()
    train_all = np.array([i for i, m in enumerate(meta) if m["part"] == "training"], dtype=np.int64)
    print(f"Official split: train={len(train_all)} (pos={y[train_all].sum()}), "
          f"test={len(test_idx)} (pos={y[test_idx].sum()})", flush=True)

    nodes, scene = load_encoded(raw)
    vis_mm = open_visual_memmap()
    obj_targets = participant_targets(meta, raw, train_all)

    groups = np.array([f"{y[i]}-{(int(meta[i]['clip_id'])-1)//20}" for i in train_all])
    skf = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=34)
    splits = list(skf.split(train_all, y[train_all], groups))

    save_dir = OUT / "gpu_checkpoints"
    oof_preds = {}
    test_preds = {}

    for arch in args.archs:
        oof = np.zeros((len(train_all), PRE), dtype=np.float64)
        te_folds = []
        for fold, (a, b) in enumerate(splits):
            tr_idx = train_all[a]
            va_idx = train_all[b]
            va_p, te_p = train_one_fold(
                arch, fold, tr_idx, va_idx, test_idx, vis_mm, nodes, scene, y,
                obj_targets, device, epochs=args.epochs, batch_size=args.batch_size,
                lr=args.lr, seed=42 + (0 if arch == "latte" else 777), save_dir=save_dir,
            )
            oof[b] = va_p
            te_folds.append(te_p)

        oof_preds[arch] = oof
        test_preds[arch] = np.mean(te_folds, axis=0)
        print(f"=== {arch.upper()} OOF Summary ===", flush=True)
        print(f"  OOF AP={average_precision_score(y[train_all], oof.max(1)):.4f} "
              f"AUROC={roc_auc_score(y[train_all], oof.max(1)):.4f} "
              f"TTA@R80={tta_at_recall(y[train_all], oof, 0.80):.2f}s", flush=True)

    # Optimize ensemble weights & causal smoothing strictly on OOF (zero test leakage!)
    y_tr = y[train_all]
    prior = float(y_tr.mean())
    best_cfg = None
    best_oof_score = -1.0

    weights_grid = [(1.0, 0.0)] if len(args.archs) == 1 else [
        (w / 10.0, 1.0 - w / 10.0) for w in range(11)
    ]
    for w_tuple in weights_grid:
        if len(args.archs) == 1:
            blend_oof = oof_preds[args.archs[0]]
        else:
            # Blend in logit space for better probability calibration
            l0 = logit(oof_preds[args.archs[0]].clip(1e-5, 1 - 1e-5))
            l1 = logit(oof_preds[args.archs[1]].clip(1e-5, 1 - 1e-5))
            blend_oof = expit(w_tuple[0] * l0 + w_tuple[1] * l1)

        for alpha in (1.0, 0.6, 0.4, 0.25, 0.15):
            sm = causal_smooth(blend_oof, alpha, prior)
            s = val_score(y_tr, sm)
            if s > best_oof_score:
                best_oof_score = s
                best_cfg = (w_tuple, alpha, sm)

    w_tuple, alpha, best_oof = best_cfg

    # Platt calibration strictly on OOF
    cal = LogisticRegression(C=5.0, max_iter=300)
    cal.fit(logit(best_oof.clip(1e-5, 1 - 1e-5)).reshape(-1, 1), np.repeat(y_tr, PRE))
    cal_a, cal_b = max(1e-6, float(cal.coef_[0, 0])), float(cal.intercept_[0])
    oof_cal = expit(cal_a * logit(best_oof.clip(1e-5, 1 - 1e-5)) + cal_b)

    f1_cut, strict_cut = thresholds(y_tr, oof_cal)
    acc_cut = accuracy_cut(y_tr, oof_cal)

    # Apply locked ensemble + smoothing + calibration to official test set
    if len(args.archs) == 1:
        blend_te = test_preds[args.archs[0]]
    else:
        l0 = logit(test_preds[args.archs[0]].clip(1e-5, 1 - 1e-5))
        l1 = logit(test_preds[args.archs[1]].clip(1e-5, 1 - 1e-5))
        blend_te = expit(w_tuple[0] * l0 + w_tuple[1] * l1)

    sm_te = causal_smooth(blend_te, alpha, prior)
    te_cal = expit(cal_a * logit(sm_te.clip(1e-5, 1 - 1e-5)) + cal_b)

    y_te = y[test_idx]
    res_f1 = metrics(y_te, te_cal, f1_cut)
    res_f1["recall_integrated_mtta_s"] = recall_mean_tta(y_te, te_cal)
    res_f1["tta_r80_s"] = tta_at_recall(y_te, te_cal, 0.80)
    res_f1["bootstrap_95"] = bootstrap(y_te, te_cal, f1_cut, [f"{y[i]}-{meta[i]['clip_id']}" for i in test_idx])

    res_acc = metrics(y_te, te_cal, acc_cut)
    res_acc["recall_integrated_mtta_s"] = recall_mean_tta(y_te, te_cal)
    res_acc["tta_r80_s"] = tta_at_recall(y_te, te_cal, 0.80)

    res_strict = metrics(y_te, te_cal, strict_cut)

    per_arch_test = {}
    for arch in args.archs:
        p = test_preds[arch]
        per_arch_test[arch] = {
            "ap": float(average_precision_score(y_te, p.max(1))),
            "auroc": float(roc_auc_score(y_te, p.max(1))),
            "tta_r80_s": tta_at_recall(y_te, p, 0.80),
            "mtta_s": recall_mean_tta(y_te, p),
        }

    summary = {
        "archs": args.archs,
        "ensemble_weights": dict(zip(args.archs, w_tuple)),
        "smoothing_alpha": alpha,
        "calibration": [cal_a, cal_b],
        "f1_cut": f1_cut,
        "accuracy_cut": acc_cut,
        "strict_cut": strict_cut,
        "oof_summary": {
            "ap": float(average_precision_score(y_tr, oof_cal.max(1))),
            "auroc": float(roc_auc_score(y_tr, oof_cal.max(1))),
            "accuracy_at_acc_cut": float(((oof_cal.max(1) >= acc_cut) == y_tr).mean()),
            "tta_r80_s": tta_at_recall(y_tr, oof_cal, 0.80),
        },
        "per_arch_test": per_arch_test,
        "test_f1_operating_point": res_f1,
        "test_accuracy_operating_point": res_acc,
        "test_conservative_operating_point": res_strict,
    }

    (OUT / "teacher_metrics.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(
        OUT / "teacher_predictions.npz",
        labels=y_te,
        probability=te_cal,
        oof_labels=y_tr,
        oof_probability=oof_cal,
        **{f"test_{a}": test_preds[a] for a in args.archs},
        **{f"oof_{a}": oof_preds[a] for a in args.archs},
    )

    print("\n--- Visual Teacher Test Summary ---", flush=True)
    print(f"Test AP:       {res_acc['ap']*100:.2f}%  (was 51.16%)", flush=True)
    print(f"Test AUROC:    {res_acc['auroc']*100:.2f}%  (was 68.66%)", flush=True)
    print(f"Test Accuracy: {res_acc['accuracy']*100:.2f}%  (was 52.61% / 66.74%)", flush=True)
    print(f"Test F1:       {res_f1['f1']*100:.2f}%  (was 55.51%)", flush=True)
    print(f"Test Recall:   {res_f1['recall']*100:.2f}% | Precision: {res_f1['precision']*100:.2f}%", flush=True)
    print(f"Test FAR:      {res_acc['false_alarm_rate']*100:.2f}%  (was 64.78%)", flush=True)
    print(f"Test mTTA:     {res_acc['recall_integrated_mtta_s']:.2f}s | TTA@R80: {res_acc['tta_r80_s']:.2f}s", flush=True)
    print("=============================================================", flush=True)


if __name__ == "__main__":
    main()
