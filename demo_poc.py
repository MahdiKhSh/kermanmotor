"""2D bounding-box and risk-curve replay utility for DAD sequences."""
import argparse
from pathlib import Path

import matplotlib.animation as animation
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.signal import lfilter
from scipy.special import expit, logit

from dataset import OUT, inventory
from features import FPS, PRE, SCALE
from physics_features import extract_physics
from student_models import NumericDSTAGCN, NumericGatedTCN, NumericGraphFormer
from anticipation import AnticipationDetector
from prepare_visual import open_visual_memmap

CLASS_NAMES = {1: "Person", 2: "Bike", 3: "Motorbike", 4: "Car", 5: "Bus"}
CLASS_COLORS = {1: "#ff6b6b", 2: "#ffd93d", 3: "#ff9f1c", 4: "#4ecdc4", 5: "#a29bfe"}


def causal_smooth(p, alpha, prior):
    if alpha >= 0.9999:
        return p
    initial = np.array([(1.0 - alpha) * prior], dtype=np.float64)
    return lfilter([alpha], [1.0, alpha - 1.0], p, zi=initial)[0]


def predict_single_clip_cpu(bundle, det):
    """Run strictly causal CPU inference on one clip [T, 19, 6]."""
    nodes, scene = extract_physics(det)
    curves, w_list = [], []
    nt = torch.from_numpy(nodes)[None]
    with torch.no_grad():
        for arch, w_arch in bundle["weights"].items():
            if w_arch <= 0:
                continue
            if arch == "phys_hgb" and bundle.get("hgb_models"):
                for hgb in bundle["hgb_models"]:
                    curves.append(hgb.predict_proba(scene)[:, 1])
                    w_list.append(w_arch / len(bundle["hgb_models"]))
                continue
            arch_specs = [sp for sp in bundle["specs"] if sp["arch"] == arch]
            for sp in arch_specs:
                cls_map = {"graphformer": NumericGraphFormer, "dstagcn": NumericDSTAGCN, "gatedtcn": NumericGatedTCN}
                cls = cls_map[arch]
                m = cls(node_dim=sp["node_dim"], scene_dim=sp["scene_dim"]).eval()
                sd_fp32 = {k: v.float() if v.is_floating_point() else v for k, v in sp["state_dict"].items()}
                m.load_state_dict(sd_fp32)
                st = torch.from_numpy(np.clip((scene - sp["mu"]) / sp["sd"], -6.0, 6.0))[None]
                logits, obj_logits = m(nt, st)
                curves.append(torch.sigmoid(logits).numpy()[0])
                w_list.append(w_arch / len(arch_specs))

    stacked = np.stack(curves, axis=0)
    w_arr = np.asarray(w_list, dtype=np.float64)
    w_arr /= w_arr.sum()
    mixed_logit = np.tensordot(w_arr, logit(stacked.clip(1e-5, 1 - 1e-5)), axes=(0, 0))
    lc = bundle.get("logit_center", 0.0)
    vs = bundle.get("var_scale", 1.0)
    mixed = expit(lc + vs * (mixed_logit - lc))
    disag = np.sqrt(np.tensordot(w_arr, (stacked - mixed[None]) ** 2, axes=(0, 0)))

    sm = causal_smooth(mixed, bundle["alpha"], bundle["prior"])
    a, b = bundle["cal"]
    prob = expit(a * logit(sm.clip(1e-5, 1 - 1e-5)) + b)

    dist = np.mean(((scene - bundle["ood_center"]) / bundle["ood_spread"]) ** 2, axis=-1)
    no_box = nodes[..., 0].sum(axis=-1) == 0
    unknown = no_box | (dist > bundle["ood_cut"])
    ent = -(prob * np.log2(prob.clip(1e-6, 1 - 1e-6)) + (1 - prob) * np.log2((1 - prob).clip(1e-6, 1 - 1e-6)))
    unc = np.maximum(np.clip(0.70 * ent + disag, 0.0, 1.0), unknown * 0.95)
    warn = prob >= bundle["f1_cut"]
    return prob, unc, warn, unknown


def replay_clip(det, label, clip_id, bundle, save_path: Path = None, visual=None):
    if isinstance(bundle, AnticipationDetector):
        prediction = bundle.clip(det, visual)
        prob, unc, warn, unknown = (prediction[k] for k in ("probability", "uncertainty", "warning", "unknown"))
        cut = bundle.cut
    else:
        prob, unc, warn, unknown = predict_single_clip_cpu(bundle, det)
        cut = bundle["f1_cut"]
    T = len(det)
    times = np.arange(T) / float(FPS)
    first_warn_idx = int(np.argmax(warn)) if warn.any() else None
    first_warn_t = times[first_warn_idx] if first_warn_idx is not None else None
    lead_s = (PRE - first_warn_idx) / float(FPS) if first_warn_idx is not None else None

    fig, (ax_box, ax_curve) = plt.subplots(1, 2, figsize=(13, 5.2), facecolor="#11151c")
    fig.suptitle(
        f"ADAS-01 Collision Anticipation PoC | Clip {clip_id} | GT: {'ACCIDENT' if label else 'NORMAL'}",
        color="white", fontsize=13, fontweight="bold",
    )

    # Precompute box centers for short trajectory trails
    b = np.clip(det[..., :4] / SCALE, 0.0, 1.0)
    wh = np.maximum(0.0, b[..., 2:] - b[..., :2])
    ok = (wh > 0).all(axis=-1)
    cx = (b[..., 0] + b[..., 2]) * 0.5
    cy = (b[..., 1] + b[..., 3]) * 0.5

    def update(t):
        ax_box.clear()
        ax_curve.clear()

        # Left panel: 2D Bounding Box & Trajectory Replay
        ax_box.set_facecolor("#1b222c")
        ax_box.set_xlim(0, 1)
        ax_box.set_ylim(1, 0)
        ax_box.set_title(f"2D Object Space (t = {times[t]:.2f}s / frame {t})", color="white", fontsize=10)
        ax_box.set_xlabel("Normalized X", color="#ccc")
        ax_box.set_ylabel("Normalized Y", color="#ccc")
        ax_box.tick_params(colors="#aaa")

        # Draw faint trajectory trails (past 8 frames)
        t0 = max(0, t - 8)
        for j in range(det.shape[1]):
            if ok[t, j]:
                c = CLASS_COLORS.get(int(det[t, j, 4]), "#ffffff")
                rect = patches.Rectangle(
                    (b[t, j, 0], b[t, j, 1]), wh[t, j, 0], wh[t, j, 1],
                    linewidth=1.8, edgecolor=c, facecolor="none",
                )
                ax_box.add_patch(rect)
                lbl = CLASS_NAMES.get(int(det[t, j, 4]), "Obj")
                ax_box.text(b[t, j, 0], max(0.02, b[t, j, 1] - 0.01), lbl, color=c, fontsize=7)
                # Connect past centers along matching track_id (or nearest close box)
                tid_cur = int(det[t, j, 5])
                cls_cur = int(det[t, j, 4])
                xs, ys = [cx[t, j]], [cy[t, j]]
                for tp in range(t - 1, t0 - 1, -1):
                    cand = np.flatnonzero(
                        ok[tp] & (det[tp, :, 4] == cls_cur) &
                        (((tid_cur > 0) & (det[tp, :, 5] == tid_cur)) | (np.hypot(cx[tp] - xs[-1], cy[tp] - ys[-1]) < 0.08))
                    )
                    if len(cand):
                        best_c = cand[np.argmin(np.hypot(cx[tp, cand] - xs[-1], cy[tp, cand] - ys[-1]))]
                        if np.hypot(cx[tp, best_c] - xs[-1], cy[tp, best_c] - ys[-1]) < 0.14:
                            xs.append(cx[tp, best_c])
                            ys.append(cy[tp, best_c])
                if len(xs) > 1:
                    ax_box.plot(xs[::-1], ys[::-1], color=c, alpha=0.65, linewidth=1.5)

        status_txt = "WARNING!" if warn[t] else "SAFE"
        status_col = "#ff4757" if warn[t] else "#2ed573"
        unk_txt = " | UNKNOWN/OOD" if unknown[t] else ""
        fw_txt = f"First Warning: t={first_warn_t:.2f}s (Lead={lead_s:.2f}s)" if first_warn_t is not None else "First Warning: None"
        ax_box.text(
            0.02, 0.96, f"Status: {status_txt}{unk_txt}\n{fw_txt}",
            color=status_col, fontsize=9, fontweight="bold", va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#0f131a", edgecolor=status_col, alpha=0.85),
        )

        # Right panel: Probability + Uncertainty + Threshold
        ax_curve.set_facecolor("#1b222c")
        ax_curve.set_xlim(0, times[-1])
        ax_curve.set_ylim(-0.02, 1.05)
        ax_curve.set_title("Accident Probability & Uncertainty (Causal)", color="white", fontsize=10)
        ax_curve.set_xlabel("Time (s)", color="#ccc")
        ax_curve.set_ylabel("Score [0, 1]", color="#ccc")
        ax_curve.tick_params(colors="#aaa")

        ax_curve.plot(times[:t + 1], prob[:t + 1], color="#ff6b6b", linewidth=2.2, label=f"Risk Prob ({prob[t]:.2f})")
        ax_curve.fill_between(
            times[:t + 1],
            np.clip(prob[:t + 1] - 0.25 * unc[:t + 1], 0, 1),
            np.clip(prob[:t + 1] + 0.25 * unc[:t + 1], 0, 1),
            color="#ffa502", alpha=0.25, label=f"Uncertainty ({unc[t]:.2f})",
        )
        ax_curve.axhline(cut, color="#70a1ff", linestyle="--", linewidth=1.2, label="Warning Threshold")
        if first_warn_idx is not None and t >= first_warn_idx:
            ax_curve.axvline(first_warn_t, color="#ff4757", linestyle=":", linewidth=1.5, label="First Warning")
        ax_curve.legend(loc="upper left", fontsize=8, facecolor="#11151c", labelcolor="white")
        ax_curve.grid(True, alpha=0.15)

    if save_path is not None:
        if save_path.suffix.lower() == ".png":
            update(T - 1)
            fig.tight_layout()
            fig.savefig(save_path, dpi=150, facecolor=fig.get_facecolor())
            print(f"Saved static replay snapshot to {save_path}")
        else:
            ani = animation.FuncAnimation(fig, update, frames=range(0, T, 2), interval=100)
            ani.save(save_path, writer="pillow", fps=10)
            print(f"Saved animated 2D replay to {save_path}")
    else:
        ani = animation.FuncAnimation(fig, update, frames=T, interval=50)
        plt.tight_layout()
        plt.show()
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip-index", type=int, default=0, help="Index within official test set (0..459)")
    ap.add_argument("--save", type=Path, default=None, help="Optional .gif or .png output path")
    ap.add_argument("--mode", choices=("numeric", "visual"), default="numeric")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--operating-point", choices=("f1", "accuracy", "low-far"), default="f1")
    args = ap.parse_args()

    detector = AnticipationDetector.load(OUT / f"anticipation_{args.mode}.pt", args.device)
    detector.set_operating_point(args.operating_point)
    meta, raw, y, _, _, test_idx = inventory()
    gidx = int(test_idx[args.clip_index])
    visual = open_visual_memmap()[gidx] if args.mode == "visual" else None
    replay_clip(raw[gidx], int(y[gidx]), meta[gidx]["clip_id"], detector, args.save, visual)


if __name__ == "__main__":
    main()
