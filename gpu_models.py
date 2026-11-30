"""Spatial-temporal graph attention and recurrent architectures for visual teacher training."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_pairwise_edges(nodes: torch.Tensor) -> torch.Tensor:
    """Compute pairwise geometric-kinematic edge features [B, T, N, N, 7] from node tensor.

    nodes layout (from features.py):
      0: valid (0/1)
      1:2: xy (center x, y in [0, 1])
      3:4: wh (width, height in [0, 1])
      5: sqrt_area
      6:7: vx, vy
    """
    valid = nodes[..., 0] > 0.5  # [B, T, N]
    xy = nodes[..., 1:3]         # [B, T, N, 2]
    wh = nodes[..., 3:5]         # [B, T, N, 2]
    vel = nodes[..., 6:8]        # [B, T, N, 2]

    # Pairwise relative position & velocity
    rel_xy = xy.unsqueeze(3) - xy.unsqueeze(2)    # [B, T, N, N, 2]
    dist = torch.norm(rel_xy, dim=-1, keepdim=True)  # [B, T, N, N, 1]
    rel_v = vel.unsqueeze(3) - vel.unsqueeze(2)   # [B, T, N, N, 2]
    approach = -(rel_xy * rel_v).sum(dim=-1, keepdim=True) / dist.clamp(min=0.02)
    approach = approach.clamp(-3.0, 3.0)

    # Pairwise IoU
    x1y1 = xy - 0.5 * wh
    x2y2 = xy + 0.5 * wh
    inter_min = torch.maximum(x1y1.unsqueeze(3), x1y1.unsqueeze(2))
    inter_max = torch.minimum(x2y2.unsqueeze(3), x2y2.unsqueeze(2))
    inter_wh = (inter_max - inter_min).clamp(min=0.0)
    inter = inter_wh[..., 0] * inter_wh[..., 1]
    area = (wh[..., 0] * wh[..., 1]).clamp(min=1e-6)
    union = (area.unsqueeze(3) + area.unsqueeze(2) - inter).clamp(min=1e-6)
    iou = (inter / union).unsqueeze(-1)

    # Log scale ratio
    log_scale = torch.log((area.unsqueeze(3) + 1e-4) / (area.unsqueeze(2) + 1e-4)).clamp(-4.0, 4.0).unsqueeze(-1)

    # Proximity kernel exp(-6 * dist)
    prox = torch.exp(-6.0 * dist)

    edges = torch.cat([rel_xy, dist, prox, approach, iou, log_scale], dim=-1)  # [B, T, N, N, 7]
    pair_valid = (valid.unsqueeze(3) & valid.unsqueeze(2)).unsqueeze(-1)
    return edges * pair_valid


class EdgeBiasedGraphBlock(nn.Module):
    """Multi-head spatial self-attention over [global_token, obj_1..obj_19] with learned geometric edge biases."""
    def __init__(self, d_model: int, n_heads: int = 4, edge_dim: int = 7, dropout: float = 0.2):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.edge_bias = nn.Sequential(
            nn.Linear(edge_dim, n_heads * 2),
            nn.GELU(),
            nn.Linear(n_heads * 2, n_heads),
        )
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        """
        x: [B*T, 20, D]  (index 0 is global frame token, 1..19 are objects)
        valid_mask: [B*T, 20] bool (index 0 always True)
        edges: [B*T, 19, 19, 7]
        """
        BT, M, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(BT, M, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [BT, H, 20, Dh]

        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # [BT, H, 20, 20]

        # Add pairwise geometric edge bias to object-object submatrix [1:, 1:]
        eb = self.edge_bias(edges).permute(0, 3, 1, 2)  # [BT, H, 19, 19]
        attn[:, :, 1:, 1:] = attn[:, :, 1:, 1:] + eb

        # Mask invalid object keys
        key_mask = ~valid_mask[:, None, None, :]  # [BT, 1, 1, 20]
        attn = attn.masked_fill(key_mask, -1e4)
        w = F.softmax(attn, dim=-1)
        w = self.drop(w)

        out = torch.matmul(w, v).transpose(1, 2).reshape(BT, M, D)
        x = x + self.drop(self.out_proj(out))
        x = x + self.ffn(self.norm2(x))
        return x * valid_mask.unsqueeze(-1)


class CausalDilatedConvBlock(nn.Module):
    """Strictly causal multi-scale dilated 1D convolution block (EMSA/temporal)."""
    def __init__(self, d_model: int, dilations=(1, 2, 4), dropout: float = 0.2):
        super().__init__()
        self.branches = nn.ModuleList()
        for dil in dilations:
            pad = 2 * dil  # kernel_size=3 -> causal left pad = 2*dilation
            self.branches.append(nn.Sequential(
                nn.ConstantPad1d((pad, 0), 0.0),
                nn.Conv1d(d_model, d_model, kernel_size=3, dilation=dil, groups=d_model),
                nn.Conv1d(d_model, d_model, kernel_size=1),
                nn.GELU(),
            ))
        self.fuse = nn.Sequential(
            nn.Linear(d_model * len(dilations), d_model),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        xt = x.transpose(1, 2)  # [B, D, T]
        outs = [br(xt).transpose(1, 2) for br in self.branches]
        return self.norm(x + self.fuse(torch.cat(outs, dim=-1)))


class CausalTransformerBlock(nn.Module):
    """Strictly causal temporal Transformer block with ALiBi-like recency bias."""
    def __init__(self, d_model: int, n_heads: int = 6, dropout: float = 0.2):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        # Learnable per-head exponential temporal decay slopes (positive)
        self.decay = nn.Parameter(torch.linspace(0.02, 0.35, n_heads))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # [B, H, T, T]

        # Strictly causal mask + learnable recency bias
        idx = torch.arange(T, device=x.device)
        dist = (idx[:, None] - idx[None, :]).float()  # >= 0 for causal
        causal_mask = dist < 0
        recency = -F.softplus(self.decay)[None, :, None, None] * dist.clamp(min=0.0)[None, None, :, :]
        attn = attn + recency
        attn = attn.masked_fill(causal_mask[None, None, :, :], -1e4)

        w = self.drop(F.softmax(attn, dim=-1))
        out = torch.matmul(w, v).transpose(1, 2).reshape(B, T, D)
        x = x + self.drop(self.out_proj(out))
        x = x + self.ffn(self.norm2(x))
        return x


def teacher_geometry(det):
    """Batched torch equivalent of the node and instantaneous scene inputs in features.geometry."""
    b = (det[..., :4] / det.new_tensor([1280, 720, 1280, 720])).nan_to_num().clamp(0, 1)
    wh = (b[..., 2:] - b[..., :2]).clamp_min(0)
    valid = (wh > 0).all(-1)
    area = wh.prod(-1)
    xy = .5 * (b[..., 2:] + b[..., :2])
    cls = det[..., 4].nan_to_num(nan=-1.)
    t = torch.arange(b.shape[1], device=b.device)
    prev = (t - 4).clamp_min(0)
    elapsed = (t - prev).clamp_min(1)[:, None] / 20.
    delta = xy.unsqueeze(-2) - xy[:, prev].unsqueeze(-3)
    cost = delta.norm(dim=-1) + .45 * (wh.unsqueeze(-2) - wh[:, prev].unsqueeze(-3)).abs().sum(-1)
    cost += .2 * (cls.unsqueeze(-1) != cls[:, prev].unsqueeze(-2)) + 10 * (~valid[:, prev].unsqueeze(-2))
    error, match = cost.min(-1)
    matched = (error < .17) & valid & (t >= 4)[:, None]
    old_xy = xy[:, prev].gather(-2, match[..., None].expand_as(xy))
    velocity = ((xy - old_xy) / elapsed[..., None]).clamp(-2, 2) * matched[..., None]
    growth = (((area + .0001) / (area[:, prev].gather(-1, match) + .0001)).log()
              / elapsed).clamp(-5, 5) * matched
    dist = (xy.unsqueeze(-2) - xy.unsqueeze(-3)).norm(dim=-1)
    pairs = valid.unsqueeze(-1) & valid.unsqueeze(-2) & ~torch.eye(b.shape[-2], device=b.device, dtype=torch.bool)
    nearest, j = dist.masked_fill(~pairs, 2).min(-1)
    rel = (xy - xy.gather(-2, j[..., None].expand_as(xy))) * pairs.any(-1)[..., None]
    dv = velocity - velocity.gather(-2, j[..., None].expand_as(xy))
    approach = -(rel * dv).sum(-1) / rel.norm(dim=-1).clamp_min(.02)
    approach *= matched & matched.gather(-1, j) & pairs.any(-1)
    inter = (torch.minimum(b[..., 2:].unsqueeze(-2), b[..., 2:].unsqueeze(-3))
             - torch.maximum(b[..., :2].unsqueeze(-2), b[..., :2].unsqueeze(-3))).clamp_min(0).prod(-1)
    overlap = ((inter / (area.unsqueeze(-1) + area.unsqueeze(-2) - inter).clamp_min(1e-8)) * pairs).amax(-1)
    center = 1 - 2 * (xy[..., 0] - .5).abs()
    classes = cls[..., None] == torch.arange(1, 6, device=b.device)
    size = area.sqrt()
    node = torch.cat([valid[..., None], xy, wh, size[..., None], velocity, growth[..., None] / 5,
                      matched[..., None], center[..., None], b[..., 3:4], rel,
                      (nearest * pairs.any(-1))[..., None], approach[..., None], overlap[..., None], classes], -1)
    node *= valid[..., None]
    motion = velocity.abs().sum(-1)
    proximity = ((-8 * dist).exp() * pairs).amax(-1)
    obs = torch.stack([size, size * center, b[..., 3], center, *velocity.abs().unbind(-1), motion,
                       growth.relu()/5, (-growth).relu()/5, proximity, overlap, approach.relu(),
                       rel[..., 0].abs(), matched, xy[..., 0] < .35, xy[..., 0] > .65], -1) * valid[..., None]
    count = valid.sum(-1, keepdim=True)
    scene = [count / 19, (classes & valid[..., None]).sum(-2) / 19,
             obs.sum(-2) / count.clamp_min(1), obs.amax(-2)]
    for relevance in (size * center, motion * size, proximity * (.1 + approach.relu())):
        index = relevance.masked_fill(~valid, -1).argmax(-1, keepdim=True)
        scene.append(node[..., 1:17].gather(-2, index[..., None].expand(*index.shape, 16)).squeeze(-2))
    return node, torch.cat(scene, -1)


class LATTEGraphFormer(nn.Module):
    """Visual-geometric spatio-temporal graph transformer with causal memory."""
    def __init__(self, vis_dim: int = 4096, node_dim: int = 22, scene_dim: int = 86,
                 d_spatial: int = 256, d_temp: int = 384, dropout: float = 0.28):
        super().__init__()
        self.vis_drop = nn.Dropout(dropout)
        self.frame_proj = nn.Sequential(
            nn.Linear(vis_dim, d_spatial),
            nn.LayerNorm(d_spatial),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_spatial, d_spatial),
            nn.LayerNorm(d_spatial),
        )
        self.obj_vis_proj = nn.Sequential(
            nn.Linear(vis_dim, d_spatial),
            nn.LayerNorm(d_spatial),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.obj_geo_proj = nn.Sequential(
            nn.Linear(node_dim - 1, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        self.obj_fuse = nn.Sequential(
            nn.Linear(d_spatial + 64, d_spatial),
            nn.LayerNorm(d_spatial),
            nn.GELU(),
        )
        self.scene_proj = nn.Sequential(
            nn.Linear(scene_dim, 96),
            nn.LayerNorm(96),
            nn.GELU(),
        )

        # 2-layer Edge-Biased Spatial Graph Transformer
        self.graph1 = EdgeBiasedGraphBlock(d_spatial, n_heads=4, edge_dim=7, dropout=dropout)
        self.graph2 = EdgeBiasedGraphBlock(d_spatial, n_heads=4, edge_dim=7, dropout=dropout)

        # Per-object hazard attention & auxiliary participant head
        self.obj_hazard_head = nn.Sequential(
            nn.Linear(d_spatial, d_spatial // 2),
            nn.GELU(),
            nn.Linear(d_spatial // 2, 1),
        )

        # Frame aggregation -> temporal dimension
        self.frame_fuse = nn.Sequential(
            nn.Linear(d_spatial * 3 + 96, d_temp),
            nn.LayerNorm(d_temp),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Temporal: Multi-scale Causal Dilated Conv + Causal Transformer + Causal GRU residual
        self.tcn = CausalDilatedConvBlock(d_temp, dilations=(1, 2, 4), dropout=dropout)
        self.trans1 = CausalTransformerBlock(d_temp, n_heads=6, dropout=dropout)
        self.trans2 = CausalTransformerBlock(d_temp, n_heads=6, dropout=dropout)
        self.gru = nn.GRU(d_temp, d_temp, num_layers=1, batch_first=True)
        self.gru_gate = nn.Linear(d_temp * 2, d_temp)
        self.final_norm = nn.LayerNorm(d_temp)

        self.risk_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_temp, 128),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, 1),
        )

    def forward(self, vis: torch.Tensor, nodes: torch.Tensor, scene: torch.Tensor):
        """
        vis:   [B, T, 20, 4096]  (index 0 = full frame, 1..19 = objects)
        nodes: [B, T, 19, 22]
        scene: [B, T, scene_dim]
        """
        B, T = vis.shape[:2]
        # L2-normalize visual features per token (stabilizes VGG-16 magnitudes)
        vis_n = F.normalize(vis, p=2, dim=-1, eps=1e-6)
        vis_n = self.vis_drop(vis_n)

        f_tok = self.frame_proj(vis_n[:, :, 0])              # [B, T, D]
        o_vis = self.obj_vis_proj(vis_n[:, :, 1:])           # [B, T, 19, D]
        o_geo = self.obj_geo_proj(nodes[..., 1:])            # [B, T, 19, 64]
        o_tok = self.obj_fuse(torch.cat([o_vis, o_geo], -1)) # [B, T, 19, D]

        valid_obj = nodes[..., 0] > 0.5                      # [B, T, 19]
        o_tok = o_tok * valid_obj.unsqueeze(-1)

        tokens = torch.cat([f_tok.unsqueeze(2), o_tok], dim=2)  # [B, T, 20, D]
        valid_all = torch.cat([torch.ones((B, T, 1), dtype=torch.bool, device=vis.device), valid_obj], dim=2)
        edges = compute_pairwise_edges(nodes)                   # [B, T, 19, 19, 7]

        # Run spatial graph transformer per frame
        tok_flat = tokens.reshape(B * T, 20, -1)
        val_flat = valid_all.reshape(B * T, 20)
        edg_flat = edges.reshape(B * T, 19, 19, 7)

        tok_flat = self.graph1(tok_flat, val_flat, edg_flat)
        tok_flat = self.graph2(tok_flat, val_flat, edg_flat)
        tokens = tok_flat.reshape(B, T, 20, -1)

        g_out = tokens[:, :, 0]        # [B, T, D]
        o_out = tokens[:, :, 1:]       # [B, T, 19, D]

        # Dynamic Spatial Attention (DSA) + auxiliary object hazard logits
        obj_logits = self.obj_hazard_head(o_out).squeeze(-1)  # [B, T, 19]
        att_logits = obj_logits.masked_fill(~valid_obj, -1e4)
        att_w = F.softmax(att_logits, dim=-1) * valid_obj
        att_pool = (att_w.unsqueeze(-1) * o_out).sum(dim=2)   # [B, T, D]
        max_pool = o_out.masked_fill(~valid_obj.unsqueeze(-1), -1e4).amax(dim=2)
        has_any = valid_obj.any(dim=-1, keepdim=True)
        max_pool = torch.where(has_any, max_pool, torch.zeros_like(max_pool))

        s_feat = self.scene_proj(scene)  # [B, T, 96]
        z = self.frame_fuse(torch.cat([g_out, att_pool, max_pool, s_feat], dim=-1))  # [B, T, D_temp]

        # Causal temporal modeling
        z_tcn = self.tcn(z)
        z_tr = self.trans2(self.trans1(z_tcn))
        self.gru.flatten_parameters()
        z_gru, _ = self.gru(z_tcn)
        gate = torch.sigmoid(self.gru_gate(torch.cat([z_tr, z_gru], dim=-1)))
        h = self.final_norm(gate * z_tr + (1.0 - gate) * z_gru)

        risk_logits = self.risk_head(h).squeeze(-1)  # [B, T]
        return risk_logits, obj_logits


class DSTAGCN(nn.Module):
    """Edge-gated GCN with causal GRU and dynamic temporal attention."""
    def __init__(self, vis_dim: int = 4096, node_dim: int = 22, scene_dim: int = 86,
                 d_hid: int = 256, d_rnn: int = 384, dropout: float = 0.30):
        super().__init__()
        self.vis_drop = nn.Dropout(dropout)
        self.frame_proj = nn.Sequential(
            nn.Linear(vis_dim, d_hid),
            nn.LayerNorm(d_hid),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.obj_proj = nn.Sequential(
            nn.Linear(vis_dim, d_hid),
            nn.LayerNorm(d_hid),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.geo_proj = nn.Sequential(
            nn.Linear(node_dim - 1, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        self.node_fuse = nn.Sequential(
            nn.Linear(d_hid + 64, d_hid),
            nn.LayerNorm(d_hid),
            nn.GELU(),
        )
        # Edge-gated GCN layer
        self.edge_gate = nn.Sequential(nn.Linear(7, 32), nn.GELU(), nn.Linear(32, 1))
        self.gcn_lin = nn.Linear(d_hid, d_hid)
        self.gcn_norm = nn.LayerNorm(d_hid)

        # Dynamic Spatial Attention
        self.dsa = nn.Sequential(nn.Linear(d_hid, 128), nn.Tanh(), nn.Linear(128, 1))
        self.scene_proj = nn.Sequential(nn.Linear(scene_dim, 64), nn.LayerNorm(64), nn.GELU())

        self.in_fuse = nn.Sequential(
            nn.Linear(d_hid * 2 + 64, d_rnn),
            nn.LayerNorm(d_rnn),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(d_rnn, d_rnn, num_layers=2, batch_first=True, dropout=dropout)

        # Causal Dynamic Temporal Attention (DTA) over past frames
        self.dta_q = nn.Linear(d_rnn, 128)
        self.dta_k = nn.Linear(d_rnn, 128)
        self.dta_v = nn.Linear(d_rnn, d_rnn)
        self.out_norm = nn.LayerNorm(d_rnn)
        self.risk_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_rnn * 2, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def forward(self, vis: torch.Tensor, nodes: torch.Tensor, scene: torch.Tensor):
        B, T = vis.shape[:2]
        vis_n = self.vis_drop(F.normalize(vis, p=2, dim=-1, eps=1e-6))

        f_tok = self.frame_proj(vis_n[:, :, 0])
        o_tok = self.node_fuse(torch.cat([self.obj_proj(vis_n[:, :, 1:]), self.geo_proj(nodes[..., 1:])], dim=-1))
        valid = nodes[..., 0] > 0.5  # [B, T, 19]
        o_tok = o_tok * valid.unsqueeze(-1)

        # Edge-gated GCN message passing
        edges = compute_pairwise_edges(nodes)  # [B, T, 19, 19, 7]
        adj_logits = self.edge_gate(edges).squeeze(-1)  # [B, T, 19, 19]
        pair_valid = valid.unsqueeze(3) & valid.unsqueeze(2)
        adj_logits = adj_logits.masked_fill(~pair_valid, -1e4)
        adj = F.softmax(adj_logits, dim=-1) * pair_valid
        msg = torch.matmul(adj, self.gcn_lin(o_tok))
        o_tok = self.gcn_norm(o_tok + F.gelu(msg)) * valid.unsqueeze(-1)

        # Dynamic Spatial Attention
        obj_logits = self.dsa(o_tok).squeeze(-1)  # [B, T, 19]
        att = F.softmax(obj_logits.masked_fill(~valid, -1e4), dim=-1) * valid
        o_pool = (att.unsqueeze(-1) * o_tok).sum(dim=2)

        x = self.in_fuse(torch.cat([f_tok, o_pool, self.scene_proj(scene)], dim=-1))
        self.gru.flatten_parameters()
        h, _ = self.gru(x)  # [B, T, D_rnn]

        # Strictly causal Dynamic Temporal Attention (DTA)
        q = self.dta_q(h)
        k = self.dta_k(h)
        v = self.dta_v(h)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(128.0)
        causal_mask = torch.triu(torch.ones(T, T, device=vis.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal_mask[None, :, :], -1e4)
        w = F.softmax(scores, dim=-1)
        ctx = self.out_norm(torch.matmul(w, v))

        risk_logits = self.risk_head(torch.cat([h, ctx], dim=-1)).squeeze(-1)
        return risk_logits, obj_logits
