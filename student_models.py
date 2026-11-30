"""Compact causal graph-temporal models operating on numeric object trajectories."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from gpu_models import CausalDilatedConvBlock, CausalTransformerBlock, EdgeBiasedGraphBlock


def compute_physics_edges(nodes: torch.Tensor) -> torch.Tensor:
    """Compute 10-dim pairwise collision physics edge features [B, T, N, N, 10] from numeric nodes."""
    valid = nodes[..., 0] > 0.5
    xy = nodes[..., 1:3]
    wh = nodes[..., 3:5]
    vel = nodes[..., 6:8]

    rel_xy = xy.unsqueeze(3) - xy.unsqueeze(2)
    dist = torch.norm(rel_xy, dim=-1, keepdim=True)
    rel_v = vel.unsqueeze(3) - vel.unsqueeze(2)
    rel_v_sq = (rel_v * rel_v).sum(dim=-1, keepdim=True)
    dot_rv = (rel_xy * rel_v).sum(dim=-1, keepdim=True)

    # Closing speed
    approach = (-dot_rv / dist.clamp(min=0.02)).clamp(-3.0, 3.0)

    # Exact 2D Closest Point of Approach (TTCA & DCPA)
    ttca = (-dot_rv / (rel_v_sq + 1e-4)).clamp(0.0, 3.0)
    dcpa = torch.norm(rel_xy + rel_v * ttca, dim=-1, keepdim=True).clamp(0.0, 2.0)
    cpa_risk = torch.exp(-12.0 * dcpa) * torch.exp(-1.0 * ttca)

    # Pairwise IoU
    x1y1 = xy - 0.5 * wh
    x2y2 = xy + 0.5 * wh
    inter_wh = (torch.minimum(x2y2.unsqueeze(3), x2y2.unsqueeze(2)) -
                torch.maximum(x1y1.unsqueeze(3), x1y1.unsqueeze(2))).clamp(min=0.0)
    inter = inter_wh[..., 0] * inter_wh[..., 1]
    area = (wh[..., 0] * wh[..., 1]).clamp(min=1e-6)
    iou = (inter / (area.unsqueeze(3) + area.unsqueeze(2) - inter).clamp(min=1e-6)).unsqueeze(-1)
    log_scale = torch.log((area.unsqueeze(3) + 1e-4) / (area.unsqueeze(2) + 1e-4)).clamp(-4.0, 4.0).unsqueeze(-1)
    prox = torch.exp(-6.0 * dist)

    edges = torch.cat([
        rel_xy, dist, prox, approach, iou, log_scale, ttca / 3.0, dcpa, cpa_risk
    ], dim=-1)  # [B, T, N, N, 10]
    pair_valid = (valid.unsqueeze(3) & valid.unsqueeze(2)).unsqueeze(-1)
    return edges * pair_valid


class NumericGraphFormer(nn.Module):
    """Compact Numeric-Only Spatio-Temporal Graph Transformer (CPU real-time capable)."""
    def __init__(self, node_dim: int = 40, scene_dim: int = 156,
                 d_spatial: int = 96, d_temp: int = 144, dropout: float = 0.22):
        super().__init__()
        self.obj_enc = nn.Sequential(
            nn.Linear(node_dim - 1, d_spatial),
            nn.LayerNorm(d_spatial),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_spatial, d_spatial),
            nn.LayerNorm(d_spatial),
        )
        self.scene_tok_enc = nn.Sequential(
            nn.Linear(scene_dim, d_spatial),
            nn.LayerNorm(d_spatial),
            nn.GELU(),
        )
        self.graph1 = EdgeBiasedGraphBlock(d_spatial, n_heads=4, edge_dim=10, dropout=dropout)
        self.graph2 = EdgeBiasedGraphBlock(d_spatial, n_heads=4, edge_dim=10, dropout=dropout)

        self.obj_hazard_head = nn.Sequential(
            nn.Linear(d_spatial, d_spatial // 2),
            nn.GELU(),
            nn.Linear(d_spatial // 2, 1),
        )
        self.frame_fuse = nn.Sequential(
            nn.Linear(d_spatial * 3, d_temp),
            nn.LayerNorm(d_temp),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.tcn = CausalDilatedConvBlock(d_temp, dilations=(1, 2, 4), dropout=dropout)
        self.trans1 = CausalTransformerBlock(d_temp, n_heads=4, dropout=dropout)
        self.trans2 = CausalTransformerBlock(d_temp, n_heads=4, dropout=dropout)
        self.gru = nn.GRU(d_temp, d_temp, num_layers=1, batch_first=True)
        self.gru_gate = nn.Linear(d_temp * 2, d_temp)
        self.final_norm = nn.LayerNorm(d_temp)
        self.risk_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_temp, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, nodes: torch.Tensor, scene: torch.Tensor):
        B, T = nodes.shape[:2]
        valid_obj = nodes[..., 0] > 0.5
        o_tok = self.obj_enc(nodes[..., 1:]) * valid_obj.unsqueeze(-1)
        g_tok = self.scene_tok_enc(scene)

        tokens = torch.cat([g_tok.unsqueeze(2), o_tok], dim=2)  # [B, T, 20, D]
        valid_all = torch.cat([torch.ones((B, T, 1), dtype=torch.bool, device=nodes.device), valid_obj], dim=2)
        edges = compute_physics_edges(nodes)

        tok_flat = tokens.reshape(B * T, 20, -1)
        val_flat = valid_all.reshape(B * T, 20)
        edg_flat = edges.reshape(B * T, 19, 19, 10)
        tok_flat = self.graph2(self.graph1(tok_flat, val_flat, edg_flat), val_flat, edg_flat)
        tokens = tok_flat.reshape(B, T, 20, -1)

        g_out = tokens[:, :, 0]
        o_out = tokens[:, :, 1:]

        obj_logits = self.obj_hazard_head(o_out).squeeze(-1)
        att_w = F.softmax(obj_logits.masked_fill(~valid_obj, -1e4), dim=-1) * valid_obj
        att_pool = (att_w.unsqueeze(-1) * o_out).sum(dim=2)
        max_pool = o_out.masked_fill(~valid_obj.unsqueeze(-1), -1e4).amax(dim=2)
        max_pool = torch.where(valid_obj.any(dim=-1, keepdim=True), max_pool, torch.zeros_like(max_pool))

        z = self.frame_fuse(torch.cat([g_out, att_pool, max_pool], dim=-1))
        z_tcn = self.tcn(z)
        z_tr = self.trans2(self.trans1(z_tcn))
        self.gru.flatten_parameters()
        z_gru, _ = self.gru(z_tcn)
        gate = torch.sigmoid(self.gru_gate(torch.cat([z_tr, z_gru], dim=-1)))
        h = self.final_norm(gate * z_tr + (1.0 - gate) * z_gru)
        risk_logits = self.risk_head(h).squeeze(-1)
        return risk_logits, obj_logits


class NumericDSTAGCN(nn.Module):
    """Complementary Compact Numeric-Only Edge-Gated GCN + 2-Layer Causal GRU + Causal DTA."""
    def __init__(self, node_dim: int = 40, scene_dim: int = 156,
                 d_hid: int = 96, d_rnn: int = 144, dropout: float = 0.24):
        super().__init__()
        self.obj_enc = nn.Sequential(
            nn.Linear(node_dim - 1, d_hid),
            nn.LayerNorm(d_hid),
            nn.GELU(),
        )
        self.edge_gate = nn.Sequential(nn.Linear(10, 32), nn.GELU(), nn.Linear(32, 1))
        self.gcn_lin = nn.Linear(d_hid, d_hid)
        self.gcn_norm = nn.LayerNorm(d_hid)
        self.dsa = nn.Sequential(nn.Linear(d_hid, 64), nn.Tanh(), nn.Linear(64, 1))
        self.scene_enc = nn.Sequential(nn.Linear(scene_dim, d_hid), nn.LayerNorm(d_hid), nn.GELU())
        self.in_fuse = nn.Sequential(
            nn.Linear(d_hid * 2, d_rnn),
            nn.LayerNorm(d_rnn),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(d_rnn, d_rnn, num_layers=2, batch_first=True, dropout=dropout)
        self.dta_q = nn.Linear(d_rnn, 64)
        self.dta_k = nn.Linear(d_rnn, 64)
        self.dta_v = nn.Linear(d_rnn, d_rnn)
        self.out_norm = nn.LayerNorm(d_rnn)
        self.risk_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_rnn * 2, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, nodes: torch.Tensor, scene: torch.Tensor):
        B, T = nodes.shape[:2]
        valid = nodes[..., 0] > 0.5
        o_tok = self.obj_enc(nodes[..., 1:]) * valid.unsqueeze(-1)
        edges = compute_physics_edges(nodes)

        pair_valid = valid.unsqueeze(3) & valid.unsqueeze(2)
        adj_logits = self.edge_gate(edges).squeeze(-1).masked_fill(~pair_valid, -1e4)
        adj = F.softmax(adj_logits, dim=-1) * pair_valid
        o_tok = self.gcn_norm(o_tok + F.gelu(torch.matmul(adj, self.gcn_lin(o_tok)))) * valid.unsqueeze(-1)

        obj_logits = self.dsa(o_tok).squeeze(-1)
        att = F.softmax(obj_logits.masked_fill(~valid, -1e4), dim=-1) * valid
        o_pool = (att.unsqueeze(-1) * o_tok).sum(dim=2)

        x = self.in_fuse(torch.cat([self.scene_enc(scene), o_pool], dim=-1))
        self.gru.flatten_parameters()
        h, _ = self.gru(x)

        scores = torch.matmul(self.dta_q(h), self.dta_k(h).transpose(-2, -1)) / math.sqrt(64.0)
        causal_mask = torch.triu(torch.ones(T, T, device=nodes.device, dtype=torch.bool), diagonal=1)
        w = F.softmax(scores.masked_fill(causal_mask[None, :, :], -1e4), dim=-1)
        ctx = self.out_norm(torch.matmul(w, self.dta_v(h)))
        risk_logits = self.risk_head(torch.cat([h, ctx], dim=-1)).squeeze(-1)
        return risk_logits, obj_logits


class GatedCausalResBlock(nn.Module):
    """WaveNet / SSM-inspired Gated Causal Dilated Residual Block."""
    def __init__(self, d_model: int, dilation: int, dropout: float = 0.25):
        super().__init__()
        self.pad = 2 * dilation
        self.conv_f = nn.Conv1d(d_model, d_model, kernel_size=3, dilation=dilation)
        self.conv_g = nn.Conv1d(d_model, d_model, kernel_size=3, dilation=dilation)
        self.proj = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = F.pad(x.transpose(1, 2), (self.pad, 0))
        z = torch.tanh(self.conv_f(xt)) * torch.sigmoid(self.conv_g(xt))
        z = self.drop(self.proj(z)).transpose(1, 2)
        return self.norm(x + z)


class NumericGatedTCN(nn.Module):
    """3rd Complementary Numeric Architecture: Nested Agent-Pair Interaction Graph +
    5-Layer Gated Causal Dilated WaveNet/TCN (inspired by Graph(Graph) WACV 2024).
    """
    def __init__(self, node_dim: int = 47, scene_dim: int = 252,
                 d_obj: int = 96, d_temp: int = 144, dropout: float = 0.26):
        super().__init__()
        self.obj_enc = nn.Sequential(
            nn.Linear(node_dim - 1, d_obj),
            nn.LayerNorm(d_obj),
            nn.GELU(),
        )
        self.pair_mlp = nn.Sequential(
            nn.Linear(d_obj * 2 + 10, d_obj),
            nn.LayerNorm(d_obj),
            nn.GELU(),
        )
        self.obj_hazard = nn.Sequential(nn.Linear(d_obj, 48), nn.GELU(), nn.Linear(48, 1))
        self.scene_enc = nn.Sequential(
            nn.Linear(scene_dim, d_obj),
            nn.LayerNorm(d_obj),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.in_proj = nn.Sequential(
            nn.Linear(d_obj * 3, d_temp),
            nn.LayerNorm(d_temp),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList([
            GatedCausalResBlock(d_temp, dilation=d, dropout=dropout)
            for d in (1, 2, 4, 8, 16)
        ])
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_temp, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, nodes: torch.Tensor, scene: torch.Tensor):
        valid = nodes[..., 0] > 0.5
        z = self.obj_enc(nodes[..., 1:]) * valid.unsqueeze(-1)  # [B, T, N, D]
        edges = compute_physics_edges(nodes)                    # [B, T, N, N, 10]
        pair_valid = valid.unsqueeze(3) & valid.unsqueeze(2) & ~torch.eye(
            nodes.shape[2], dtype=torch.bool, device=nodes.device
        )[None, None]

        # Select highest-hazard / closest interaction partner per object using CPA risk + proximity
        pair_score = (edges[..., 9] * 3.0 + edges[..., 3]).masked_fill(~pair_valid, -1e4)
        best_j = pair_score.argmax(dim=-1)  # [B, T, N]
        partner_z = torch.gather(z, 2, best_j.unsqueeze(-1).expand_as(z))
        partner_e = torch.gather(edges, 3, best_j.unsqueeze(-1).unsqueeze(-1).expand(*z.shape[:3], 1, 10)).squeeze(3)
        has_p = pair_valid.any(dim=-1, keepdim=True)
        inter_z = self.pair_mlp(torch.cat([z, partner_z * has_p, partner_e * has_p], dim=-1)) * valid.unsqueeze(-1)

        obj_logits = self.obj_hazard(inter_z).squeeze(-1)
        att = F.softmax(obj_logits.masked_fill(~valid, -1e4), dim=-1) * valid
        att_pool = (att.unsqueeze(-1) * inter_z).sum(dim=2)
        max_pool = inter_z.masked_fill(~valid.unsqueeze(-1), -1e4).amax(dim=2)
        max_pool = torch.where(valid.any(dim=-1, keepdim=True), max_pool, torch.zeros_like(max_pool))

        h = self.in_proj(torch.cat([att_pool, max_pool, self.scene_enc(scene)], dim=-1))
        for blk in self.blocks:
            h = blk(h)
        return self.head(h).squeeze(-1), obj_logits
