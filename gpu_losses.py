"""Multi-term anticipation loss with exponential time weighting, ranking, and temporal consistency."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class AnticipationLoss(nn.Module):
    def __init__(self, pre_frames: int = 90, fps: float = 20.0, tau: float = 1.6,
                 gamma: float = 1.5, neg_weight: float = 1.35, clip_weight: float = 0.8,
                 rank_weight: float = 0.4, riskprop_weight: float = 0.15,
                 mono_weight: float = 0.10, aux_weight: float = 0.25):
        super().__init__()
        self.pre_frames = pre_frames
        self.fps = fps
        self.tau = tau
        self.gamma = gamma
        self.neg_weight = neg_weight
        self.clip_weight = clip_weight
        self.rank_weight = rank_weight
        self.riskprop_weight = riskprop_weight
        self.mono_weight = mono_weight
        self.aux_weight = aux_weight

        # Exponential anticipation weights w(t) = exp(-max(0, t_a - t) / (fps * tau))
        t = torch.arange(pre_frames, dtype=torch.float32)
        exp_w = torch.exp(-(pre_frames - 1 - t) / (fps * tau))
        # Blend a small floor so early frames still get gradient signal
        self.register_buffer("pos_time_w", 0.20 + 0.80 * exp_w)

    def forward(self, risk_logits: torch.Tensor, labels: torch.Tensor,
                obj_logits: torch.Tensor = None, obj_targets: torch.Tensor = None):
        """
        risk_logits: [B, T]
        labels:      [B] float32 (0 or 1)
        obj_logits:  [B, T, 19] optional
        obj_targets: [B, T, 19] int8 (-1 ignore, 0 normal, 1 accident participant)
        """
        B, T = risk_logits.shape
        y = labels.float()
        y_frame = y[:, None].expand(B, T)

        # 1. Exponentially-Weighted Focal Anticipation Loss (BA-LEA)
        bce = F.binary_cross_entropy_with_logits(risk_logits, y_frame, reduction="none")
        p = torch.sigmoid(risk_logits)
        pt = y_frame * p + (1.0 - y_frame) * (1.0 - p)
        focal = (1.0 - pt).clamp(min=1e-4).pow(self.gamma)

        time_w = self.pos_time_w[:T].unsqueeze(0)  # [1, T]
        frame_w = y_frame * time_w + (1.0 - y_frame) * self.neg_weight
        loss_frame = (bce * focal * frame_w).mean()

        # 2. Clip-Level Peak (smooth LogSumExp over last 60 frames + full prefix) BCE
        # Using smooth max (tau_lse=0.25) gives crisp peak supervision while keeping smooth gradients
        tau_lse = 0.25
        clip_logit = tau_lse * torch.logsumexp(risk_logits / tau_lse, dim=1) - tau_lse * torch.log(
            torch.tensor(float(T), device=risk_logits.device)
        )
        # Also include top-5 mean logit (directly targets peak false alarms on negatives!)
        top5_logit = risk_logits.topk(k=min(5, T), dim=1).values.mean(dim=1)
        loss_clip = (
            0.5 * F.binary_cross_entropy_with_logits(clip_logit, y) +
            0.5 * F.binary_cross_entropy_with_logits(top5_logit, y)
        )

        # 3. Pairwise AUC / AP Ranking Loss on peak clip logits
        pos_mask = y > 0.5
        neg_mask = ~pos_mask
        if pos_mask.any() and neg_mask.any():
            pos_s = top5_logit[pos_mask]
            neg_s = top5_logit[neg_mask]
            # Margin ranking: want pos_s > neg_s + 1.0
            diff = neg_s.unsqueeze(0) - pos_s.unsqueeze(1) + 1.0
            loss_rank = F.softplus(diff).mean()
        else:
            loss_rank = risk_logits.new_zeros(())

        # 4. RiskProp (CVPR 2026): Future-Frame Consistency + Adaptive Monotonic Constraint
        loss_future = ((p[:, :-1] - p[:, 1:].detach()) ** 2).mean()
        if pos_mask.any():
            p_pos = p[pos_mask]
            # Encourage non-decreasing risk on positive clips
            loss_mono = F.relu(p_pos[:, :-1] - p_pos[:, 1:] - 0.01).mean()
        else:
            loss_mono = risk_logits.new_zeros(())

        total = (
            loss_frame
            + self.clip_weight * loss_clip
            + self.rank_weight * loss_rank
            + self.riskprop_weight * loss_future
            + self.mono_weight * loss_mono
        )

        # 5. Auxiliary Participant Supervision Loss (train split only)
        if obj_logits is not None and obj_targets is not None and self.aux_weight > 0:
            mask = obj_targets >= 0
            if mask.any():
                target_f = obj_targets.clamp(min=0).float()
                aux_bce = F.binary_cross_entropy_with_logits(obj_logits, target_f, reduction="none")
                aux_w = mask.float() * (1.0 + 3.0 * (obj_targets == 1).float())
                loss_aux = (aux_bce * aux_w).sum() / aux_w.sum().clamp(min=1.0)
                total = total + self.aux_weight * loss_aux

        return total
