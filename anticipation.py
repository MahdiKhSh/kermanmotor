"""Causal GPU descriptors and a kernel classifier for DAD detection streams."""
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from dataset import OUT
from features import FPS, PRE
from gpu_models import LATTEGraphFormer, teacher_geometry


def resolve_device(name="auto"):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested. Install a CUDA-enabled PyTorch build.")
    return torch.device(name)


def stacked_frame(frame, *, aligned=False):
    a = np.asarray(frame, dtype=np.float32)
    if a.size == 0:
        return np.zeros((19, 6), dtype=np.float32)
    if a.ndim != 2 or a.shape[1] != 6:
        raise ValueError("Each object must be [x1,y1,x2,y2,class,track]")
    if len(a) > 19:
        if aligned:
            raise ValueError("Visual inputs require at most 19 aligned detections per frame")
        wh = np.maximum(0, a[:, 2:4] - a[:, :2])
        a = a[np.argsort(-wh.prod(1), kind="stable")[:19]]
    return np.pad(a, ((0, 19-len(a)), (0, 0)))


def lagged(x, lag):
    times = (torch.arange(x.shape[1], device=x.device) - lag).clamp_min(0)
    return x.index_select(1, times)


def trailing(x, window):
    total = F.pad(x.cumsum(1), (0, 0, 1, 0))
    end = torch.arange(1, total.shape[1], device=x.device)
    start = (end - window).clamp_min(0)
    return (total[:, end] - total[:, start]) / (end - start)[:, None]


def geometry_frames(det):
    """Aggregate object motion by class and location, independently of tracker IDs."""
    box = (det[..., :4].float() / det.new_tensor([1280, 720, 1280, 720])).nan_to_num().clamp(0, 1)
    wh = (box[..., 2:] - box[..., :2]).clamp_min(0)
    valid = (wh > 0).all(-1)
    xy = (box[..., 2:] + box[..., :2]) / 2
    size = wh.prod(-1).sqrt()
    cls = det[..., 4]
    car = (cls == 4) | (cls == 5)
    road_user = (cls >= 1) & (cls <= 3)
    masks = torch.stack([valid, valid & car, valid & road_user, valid & (cls == 3),
                         valid & (cls == 1), valid & ((xy[..., 0] - .5).abs() < .24)], -1).float()
    count = masks.sum(-2)
    parts = [xy[..., 0], xy[..., 1], box[..., 3], wh[..., 0], wh[..., 1], size]
    for lag in (2, 6, 16):
        prev_xy, prev_wh = lagged(xy, lag), lagged(wh, lag)
        dist = torch.cdist(xy, prev_xy) + .45 * torch.cdist(wh, prev_wh, p=1)
        dist += .2 * (cls.unsqueeze(-1) != lagged(cls, lag).unsqueeze(-2))
        dist.masked_fill_(~lagged(valid, lag).unsqueeze(-2), 10.)
        error, match = dist.min(-1)
        ok = valid & (error < .16 + .018 * lag)
        ok[:, :lag] = False
        vel = (xy - prev_xy.gather(-2, match.unsqueeze(-1).expand_as(xy))) * (FPS / lag)
        growth = ((size + .01) / (lagged(size, lag).gather(-1, match) + .01)).log() * (FPS / lag)
        vx, vy = (vel.clamp(-3, 3) * ok.unsqueeze(-1)).unbind(-1)
        growth = growth.clamp(-5, 5) * ok
        parts.extend([ok.float(), vx, vy, vx.abs(), vy.abs(), growth.relu(), (-growth).relu(),
                      growth.relu() * size, (-(xy[..., 0] - .5).sign() * vx).relu() * box[..., 3]])
    obs = torch.stack(parts, -1)
    mean = masks.transpose(-1, -2) @ obs / count.clamp_min(1).unsqueeze(-1)
    maximum = (masks.transpose(-1, -2).unsqueeze(-1) * obs.unsqueeze(-3)).amax(-2)
    # A coarse spatial distribution retains lane position and apparent size.
    centers = torch.linspace(.0, 1., 5, device=box.device)
    hx = (1 - 4 * (xy[..., 0, None] - centers).abs()).relu()
    hy = (1 - 4 * (box[..., 3, None] - centers).abs()).relu()
    grid = (hx.unsqueeze(-1) * hy.unsqueeze(-2)).flatten(-2)
    occupancy = masks[..., :3].transpose(-1, -2) @ grid
    return torch.cat([count.log1p(), mean.flatten(2), maximum.flatten(2), occupancy.flatten(2).log1p()], -1)


def appearance_frames(vis):
    """Compare whole-frame and ROI embeddings over causal lags, ignoring padded proposals."""
    if vis.ndim != 4 or vis.shape[-2:] != (20, 4096):
        raise ValueError("Expected DAD appearance features [batch, time, 20, 4096]")
    vis = F.normalize(vis.float().nan_to_num(), dim=-1)
    objects = vis[:, :, 1:]
    scene = vis[:, :, 0]
    pooled = F.normalize(objects.sum(-2), dim=-1)
    peak = F.normalize(objects.amax(-2), dim=-1)
    valid = objects.abs().sum(-1) > 0
    count = valid.sum(-1).clamp_min(1)
    features = [count.log1p(), (scene * pooled).sum(-1), (pooled * peak).sum(-1)]
    for lag in (1, 4, 10, 24, 48):
        for token in (scene, pooled, peak):
            prev = lagged(token, lag)
            delta = (token - prev).abs()
            features.extend([(token * prev).sum(-1), delta.sum(-1) / 64., delta.amax(-1)])
        # Match appearances across proposals in both directions. A new proposal and
        # a disappearing proposal carry different evidence when the camera moves.
        match = objects @ lagged(objects, lag).transpose(-1, -2)
        previous_valid = lagged(valid, lag)
        for similarity, mask in ((match.amax(-1), valid), (match.amax(-2), previous_valid)):
            change = (1 - similarity.clamp(0, 1)) * mask
            n = mask.sum(-1).clamp_min(1)
            features.extend([change.sum(-1) / n, change.amax(-1), change.square().sum(-1) / n,
                             ((change > .35) & mask).sum(-1) / n])
    return torch.stack(features, -1)


def describe(det, vis=None):
    geo = geometry_frames(det)
    pieces = [trailing(geo, 7), trailing(geo, 35), trailing(geo, 90)]
    if vis is not None:
        if vis.shape[:2] != det.shape[:2]:
            raise ValueError("Appearance and detections must share batch size and frame count")
        app = appearance_frames(vis)
        pieces.extend([trailing(app, 5), trailing(app, 24), trailing(app, 60)])
    return torch.cat(pieces, -1)


def standardize(x, center, scale):
    return F.normalize(((x - center) / scale).clamp(-5, 5), dim=-1)


def kernel(x, anchors):
    # Unit-length descriptors make squared Euclidean distance equal to 2 - 2*cosine.
    cosine = (x @ anchors.T).clamp(-1, 1)
    return (.5 * (cosine - 1).exp() + .5 * (4 * (cosine - 1)).exp())


def prefix_head(dim):
    return torch.nn.Sequential(torch.nn.Dropout(.25), torch.nn.Linear(dim, 128),
                               torch.nn.LayerNorm(128), torch.nn.GELU(), torch.nn.Dropout(.35),
                               torch.nn.Linear(128, 64), torch.nn.GELU(), torch.nn.Linear(64, 1))


class VisualFold(torch.nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.network = LATTEGraphFormer(node_dim=spec["node_dim"], scene_dim=len(spec["mu"]))
        self.network.load_state_dict(spec["state_dict"])
        self.register_buffer("mu", spec["mu"].float())
        self.register_buffer("sd", spec["sd"].float())

    def forward(self, vis, nodes, scene):
        scaled = ((scene - self.mu) / self.sd).clamp(-6, 6)
        return self.network(vis.float(), nodes, scaled)[0].sigmoid()


class AnticipationDetector:
    def __init__(self, package, device="auto"):
        self.device = resolve_device(device)
        self.p = package
        for key in ("anchors", "center", "scale", "coef"):
            if key in package:
                setattr(self, key, package[key].to(device=self.device, dtype=torch.float32))
        self.cut = package["f1_cut"]
        self.neural_weight = package.get("neural_weight", 0.)
        if self.neural_weight:
            self.head = prefix_head(len(self.center)).to(self.device).eval()
            self.head.load_state_dict(package["head"])
        self.teachers = [VisualFold(s).to(self.device).eval() for s in package.get("teachers", [])]

    @classmethod
    def load(cls, path=OUT / "anticipation_numeric.pt", device="auto"):
        path = Path(path)
        package = torch.load(path, map_location="cpu", weights_only=True)
        if package.get("teacher_file"):
            package["teachers"] = torch.load(path.with_name(package["teacher_file"]), map_location="cpu", weights_only=True)
        return cls(package, device)

    def set_operating_point(self, mode):
        self.cut = self.p[{"accuracy": "acc_cut", "f1": "f1_cut", "low-far": "strict_cut"}[mode]]

    def scores(self, features):
        x = standardize(features, self.center, self.scale)
        score = kernel(x, self.anchors) @ self.coef + self.p["bias"]
        if self.neural_weight:
            neural = self.head(x * x.shape[-1] ** .5).squeeze(-1).sigmoid()
            score = torch.lerp(score, neural, self.neural_weight)
        return score

    @torch.inference_mode()
    def batch(self, det, visual=None):
        if self.p["visual"] != (visual is not None):
            raise ValueError("Use the visual checkpoint with appearance features and the numeric checkpoint with boxes alone")
        if det.ndim != 4 or det.shape[-1] != 6 or min(det.shape[:3]) < 1:
            raise ValueError("Expected detections [batch, time, objects, 6] with at least one frame and object slot")
        if visual is not None and (det.shape[2] != 19 or visual.shape != (*det.shape[:2], 20, 4096)):
            raise ValueError("Visual inputs require 19 detection slots and 20 aligned appearance tokens per frame")
        rows = []
        for i in range(0, len(det), 6):
            blocks = []
            for t in range(0, det.shape[1], PRE):
                start = max(0, t - HISTORY)
                window = (slice(i, i + 6), slice(start, t + PRE))
                block = self._window(det[window], None if visual is None else visual[window])
                blocks.append({k: v[:, t-start:] for k, v in block.items()})
            rows.append({k: np.concatenate([b[k] for b in blocks], axis=1) for k in blocks[0]})
        return {k: np.concatenate([row[k] for row in rows]) for k in rows[0]}

    @torch.inference_mode()
    def _window(self, det, visual):
        boxes = torch.as_tensor(det, device=self.device).float()
        vis = None if visual is None else torch.tensor(visual, device=self.device).float().nan_to_num(
            nan=0., posinf=0., neginf=0.)
        x = describe(boxes, vis)
        score = self.scores(x)
        if self.teachers:
            nodes, scene = teacher_geometry(boxes)
            p_teacher = torch.stack([m(vis, nodes, scene) for m in self.teachers]).mean(0)
            scale, offset = self.p["teacher_scale"]
            teacher_score = p_teacher.clamp(1e-5, 1 - 1e-5).logit() * scale + offset
            score = torch.lerp(score, teacher_score, self.p["teacher_weight"])
        a, b = self.p["cal"]
        prob = (score * a + b).sigmoid()
        invalid = ~((boxes[..., 2:4] > boxes[..., :2]).all(-1)).any(-1)
        if vis is not None:
            invalid |= vis.abs().amax(dim=(-1, -2)) == 0
        distance = (((x - self.center) / self.scale).clamp(-10, 10) ** 2).mean(-1)
        unknown = invalid | (distance > self.p["ood_cut"])
        p = prob.clamp(1e-6, 1 - 1e-6)
        entropy = -(p * p.log2() + (1 - p) * (1 - p).log2())
        unc = torch.maximum(entropy, .95 * unknown)
        return {k: v.cpu().numpy() for k, v in dict(probability=prob, warning=prob >= self.cut,
                                                    unknown=unknown, uncertainty=unc).items()}

    def clip(self, det, visual=None):
        boxes = np.stack([stacked_frame(f, aligned=visual is not None) for f in det])
        out = self.batch(boxes[None], None if visual is None else visual[None])
        return {k: v[0] for k, v in out.items()}

    def stream(self):
        return AnticipationStream(self)


HISTORY = max(90 + 16, 60 + 48)


class AnticipationStream:
    """Match the batch context exactly, including block boundaries in long streams."""
    def __init__(self, detector):
        self.detector = detector
        self.boxes = deque()
        self.visual = deque()
        self.frames_seen = 0
        self.first = None

    def step(self, frame, visual=None):
        if self.detector.p["visual"] != (visual is not None):
            raise ValueError("Supply one appearance tensor per frame for a visual stream")
        if visual is not None and (np.shape(visual) != (20, 4096) or len(frame) > 19):
            raise ValueError("Expected up to 19 detections and aligned frame appearance [20, 4096]")
        new_box = stacked_frame(frame)
        if self.frames_seen % PRE == 0:
            while len(self.boxes) > HISTORY:
                self.boxes.popleft()
                if self.visual:
                    self.visual.popleft()
        self.boxes.append(new_box)
        vis = None
        if visual is not None:
            self.visual.append(np.array(visual, copy=True))
            vis = np.stack(self.visual)[None]
        out = self.detector._window(np.stack(self.boxes)[None], vis)
        row = {k: v[0, -1].item() for k, v in out.items()}
        if row["warning"] and self.first is None:
            self.first = self.frames_seen / FPS
        self.frames_seen += 1
        return dict(row, first_warning_seconds=self.first)
