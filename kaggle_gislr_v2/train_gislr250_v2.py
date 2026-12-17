"""
SignMamba-ASL v2 250-Class Isolated Training (Google GISLR, 94,477 Clips)
==========================================================================
Upgrades over SignMambaASL250 v1 (76.29% Val Top-1):
  1. In-Model Canonical Lip-Box 3D Alignment: centers XY on lip centroid and maps to
     canonical portrait GISLR metric scale (0.035 x-rad, aspect-bounded 0.015 y-rad)
     while keeping Z centered per MediaPipe origin (face, wrist, pose) and scaled by sx.
  2. Full 3D (x, y, z) Coordinates + Velocity + True-Mask Acceleration + 20-D Hand Intrinsics.
  3. Stochastic Depth (DropPath), Aligned-Space Mixup, Frame Dropout & Cosine Classifier Head.
  4. Proper EMA buffer syncing + BN refresh + RAW vs EMA dual evaluation + JSON report export.
"""

import json
import math
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

HAND_PARENTS = [0, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19]
TIP_IDXS = [4, 8, 12, 16, 20]
MCP_IDXS = [2, 5, 9, 13, 17]
PAIR_A = [0, 0, 0, 0, 1, 1, 1, 2, 2, 3]
PAIR_B = [1, 2, 3, 4, 2, 3, 4, 3, 4, 4]


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        rand = x.new_empty(shape).bernoulli_(keep)
        return x * rand.div(keep)


class ChunkedMamba2SSD(nn.Module):
    def __init__(self, d_model=324, d_state=16, d_conv=4, expand=2, chunk_size=16):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = int(expand * d_model)
        self.chunk_size = chunk_size
        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner + 2 * d_state + 1, bias=False)
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner, kernel_size=d_conv, groups=self.d_inner, padding=d_conv - 1
        )
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        u, z, B_ssm, C_ssm, dt = torch.split(
            self.in_proj(self.norm(x)),
            [self.d_inner, self.d_inner, self.d_state, self.d_state, 1],
            dim=-1,
        )
        u_act = F.silu(self.conv1d(u.transpose(1, 2))[:, :, :T].transpose(1, 2))

        C_sz = self.chunk_size
        pad = (C_sz - (T % C_sz)) % C_sz
        if pad > 0:
            u_p = F.pad(u_act, (0, 0, 0, pad))
            B_p = F.pad(B_ssm, (0, 0, 0, pad))
            C_p = F.pad(C_ssm, (0, 0, 0, pad))
            dt_p = F.pad(dt, (0, 0, 0, pad))
        else:
            u_p, B_p, C_p, dt_p = u_act, B_ssm, C_ssm, dt

        T_pad = u_p.shape[1]
        n_chunks = T_pad // C_sz
        A = -torch.exp(self.A_log.float())
        dt_f = F.softplus(dt_p.float())
        a_log_step = (dt_f * A.view(1, 1, -1)).view(B, n_chunks, C_sz, self.d_state)
        dB_u = (dt_f * B_p.float()).view(B, n_chunks, C_sz, self.d_state)
        u_c = u_p.float().view(B, n_chunks, C_sz, self.d_inner)
        C_c = C_p.float().view(B, n_chunks, C_sz, self.d_state)

        G = torch.cumsum(a_log_step, dim=2)
        causal_mask = torch.tril(torch.ones(C_sz, C_sz, device=x.device, dtype=torch.bool))
        diff = (G.unsqueeze(3) - G.unsqueeze(2)).masked_fill(~causal_mask.view(1, 1, C_sz, C_sz, 1), -1e9)
        L = torch.exp(diff.clamp(max=0.0))
        CB = torch.einsum("bkcn,bkdn->bkcdn", C_c, dB_u)
        M = (CB * L).sum(dim=-1)
        y_diag = torch.einsum("bkcd,bkdp->bkcp", M, u_c)

        decay_to_end = torch.exp((G[:, :, -1:, :] - G).clamp(max=0.0))
        chunk_state_contrib = torch.einsum("bkcp,bkcn,bkcn->bkpn", u_c, dB_u, decay_to_end)
        chunk_decay = torch.exp(G[:, :, -1, :].clamp(max=0.0))
        decay_from_start = torch.exp(G.clamp(max=0.0))

        h = torch.zeros(B, self.d_inner, self.d_state, device=x.device, dtype=torch.float32)
        y_off_list = []
        for k in range(n_chunks):
            y_off_list.append(torch.einsum("bpn,bcn,bcn->bcp", h, C_c[:, k], decay_from_start[:, k]))
            h = h * chunk_decay[:, k].unsqueeze(1) + chunk_state_contrib[:, k]

        y_off = torch.stack(y_off_list, dim=1)
        y_total = (y_diag + y_off).reshape(B, T_pad, self.d_inner)[:, :T, :].to(x.dtype)
        y_total = y_total + u_act * self.D.to(x.dtype).view(1, 1, -1)
        return x + self.out_proj(y_total * F.silu(z))


class RoPESelfAttention(nn.Module):
    def __init__(self, d_model=324, num_heads=6, dropout=0.15):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _apply_rope(self, x):
        T = x.shape[2]
        t = torch.arange(T, device=x.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        cos = freqs.cos().to(x.dtype).view(1, 1, T, -1)
        sin = freqs.sin().to(x.dtype).view(1, 1, T, -1)
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)

    def forward(self, x, valid_mask=None):
        B, T, D = x.shape
        qkv = self.qkv(self.norm(x)).view(B, T, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = self._apply_rope(qkv[0]), self._apply_rope(qkv[1]), qkv[2]
        attn_mask = None
        if valid_mask is not None:
            attn_mask = torch.zeros(B, 1, 1, T, device=x.device, dtype=q.dtype)
            attn_mask = attn_mask.masked_fill(~valid_mask.view(B, 1, 1, T), float("-inf"))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=self.drop.p if self.training else 0.0)
        return x + self.drop(self.out_proj(out.transpose(1, 2).contiguous().view(B, T, D)))


class DepthwiseTemporalConv(nn.Module):
    def __init__(self, d_model=324, kernel_size=7, dropout=0.15):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.pw1 = nn.Linear(d_model, d_model * 2)
        self.dw = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, padding=kernel_size // 2, groups=d_model)
        self.bn = nn.BatchNorm1d(d_model)
        self.pw2 = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, valid_mask=None):
        a, b = self.pw1(self.norm(x)).chunk(2, dim=-1)
        h = (a * torch.sigmoid(b)).transpose(1, 2)
        if valid_mask is not None:
            h = h * valid_mask.unsqueeze(1).to(h.dtype)
        h = F.silu(self.bn(self.dw(h))).transpose(1, 2)
        return x + self.drop(self.pw2(h))


class HybridMambaConformerBlock(nn.Module):
    def __init__(self, d_model=324, num_heads=6, d_state=16, chunk_size=16, dropout=0.18, drop_path=0.0):
        super().__init__()
        self.mamba = ChunkedMamba2SSD(d_model=d_model, d_state=d_state, chunk_size=chunk_size)
        self.tconv = DepthwiseTemporalConv(d_model=d_model, kernel_size=7, dropout=dropout)
        self.attn = RoPESelfAttention(d_model=d_model, num_heads=num_heads, dropout=dropout)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn_in = nn.Linear(d_model, d_model * 4, bias=False)
        self.ffn_out = nn.Linear(d_model * 2, d_model, bias=False)
        self.drop = nn.Dropout(dropout)
        self.drop_path = DropPath(drop_path)

    def forward(self, x, valid_mask=None):
        h = x + self.drop_path(self.mamba(x) - x)
        h = h + self.drop_path(self.tconv(h, valid_mask=valid_mask) - h)
        h = h + self.drop_path(self.attn(h, valid_mask=valid_mask) - h)
        u, v = self.ffn_in(self.ffn_norm(h)).chunk(2, dim=-1)
        h = h + self.drop_path(self.drop(self.ffn_out(F.silu(u) * v)))
        if valid_mask is not None:
            h = h * valid_mask.unsqueeze(-1).to(h.dtype)
        return h


class SignMambaASL250v2(nn.Module):
    """Framing-invariant 3D + Acceleration + Cosine-Head SignMamba-ASL v2."""

    def __init__(self, num_classes=250, d_model=324, num_layers=4, num_heads=6, dropout=0.20, drop_path_rate=0.15):
        super().__init__()
        self.num_classes = num_classes
        self.d_model = d_model
        self.num_layers = num_layers
        self.register_buffer("hand_parents", torch.tensor(HAND_PARENTS, dtype=torch.long))
        self.register_buffer("tip_idxs", torch.tensor(TIP_IDXS, dtype=torch.long))
        self.register_buffer("mcp_idxs", torch.tensor(MCP_IDXS, dtype=torch.long))
        self.register_buffer("pair_a", torch.tensor(PAIR_A, dtype=torch.long))
        self.register_buffer("pair_b", torch.tensor(PAIR_B, dtype=torch.long))

        d_reg = d_model // 3  # 108 * 3 = 324
        # lips: pos(120) + vel(120) = 240
        # hand: norm_pos(63) + wrist_rel(63) + vel(63) + acc(63) + bones(63) + intr(20) = 335
        # pose: norm_pos(15) + vel(15) + acc(15) + wrist_to_lips_xy(2) = 47
        self.lips_stem = nn.Sequential(
            nn.LayerNorm(240), nn.Linear(240, d_reg), nn.LayerNorm(d_reg), nn.GELU(), nn.Linear(d_reg, d_reg), nn.LayerNorm(d_reg)
        )
        self.hand_stem = nn.Sequential(
            nn.LayerNorm(335), nn.Linear(335, d_reg), nn.LayerNorm(d_reg), nn.GELU(), nn.Linear(d_reg, d_reg), nn.LayerNorm(d_reg)
        )
        self.pose_stem = nn.Sequential(
            nn.LayerNorm(47), nn.Linear(47, d_reg), nn.LayerNorm(d_reg), nn.GELU(), nn.Linear(d_reg, d_reg), nn.LayerNorm(d_reg)
        )
        self.region_logits = nn.Parameter(torch.zeros(3))
        self.empty_lips = nn.Parameter(torch.zeros(d_reg))
        self.empty_hand = nn.Parameter(torch.zeros(d_reg))
        self.empty_pose = nn.Parameter(torch.zeros(d_reg))

        self.fuse_proj = nn.Sequential(nn.Linear(d_model, d_model), nn.LayerNorm(d_model), nn.GELU())
        dpr = [drop_path_rate * i / max(1, num_layers - 1) for i in range(num_layers)]
        self.blocks = nn.ModuleList(
            [HybridMambaConformerBlock(d_model=d_model, num_heads=num_heads, dropout=dropout, drop_path=dpr[i]) for i in range(num_layers)]
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.attn_pool = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.Tanh(), nn.Linear(d_model // 2, 1))
        self.head_norm = nn.LayerNorm(d_model * 2)
        self.head_drop = nn.Dropout(dropout)
        self.cos_weight = nn.Parameter(torch.randn(num_classes, d_model * 2) * 0.02)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0)))

    def _safe_diff(self, seq, present_mask):
        """Temporal difference using joint presence mask so zero-velocity stops keep true deceleration."""
        v = torch.zeros_like(seq)
        vel_mask = torch.zeros_like(present_mask)
        if seq.shape[1] > 1:
            vel_mask[:, 1:] = present_mask[:, 1:] & present_mask[:, :-1]
            v[:, 1:] = torch.where(vel_mask[:, 1:], seq[:, 1:] - seq[:, :-1], torch.zeros_like(seq[:, 1:]))
        return v.clamp(-2.5, 2.5), vel_mask

    def _canonical_align_3d(self, x_66_3):
        """Canonicalize XY to portrait lip-box metric scale; keep Z centered per MediaPipe origin."""
        nz = x_66_3.abs().sum(dim=-1, keepdim=True) > 1e-6
        xy = x_66_3[..., :2]
        z = x_66_3[..., 2:3]

        lips_xy = xy[:, :, :40, :]
        l_nz = nz[:, :, :40, :]
        l_cnt = l_nz.sum(dim=(1, 2), keepdim=True)
        has_lips = l_cnt > 0
        cnt_safe = l_cnt.clamp(min=1)

        ctr_xy = (lips_xy * l_nz).sum(dim=(1, 2), keepdim=True) / cnt_safe
        fallback_ctr = torch.tensor([0.5, 0.5], device=x_66_3.device, dtype=x_66_3.dtype).view(1, 1, 1, 2)
        ctr_xy = torch.where(has_lips, ctr_xy, fallback_ctr)

        lips_c = torch.where(l_nz, lips_xy - ctr_xy, torch.zeros_like(lips_xy))
        var_xy = (lips_c.pow(2) * l_nz).sum(dim=(1, 2), keepdim=True) / cnt_safe
        rad_xy = var_xy.sqrt()
        rx = torch.where(has_lips, rad_xy[..., :1].clamp(min=0.015), torch.full_like(rad_xy[..., :1], 0.035))
        ry_raw = torch.where(has_lips, rad_xy[..., 1:2], torch.full_like(rad_xy[..., 1:2], 0.015))
        # Bound vertical/horizontal ratio so extreme mouth opening cannot warp hand trajectories
        ry = ry_raw.clamp(min=0.30 * rx, max=0.72 * rx)

        sx = (0.035 / rx).clamp(0.4, 3.0)
        sy = (0.015 / ry).clamp(0.4, 3.0)
        xy_can = torch.where(nz, (xy - ctr_xy) * torch.cat([sx, sy], dim=-1), torch.zeros_like(xy)).clamp(-3.5, 3.5)

        # Center Z independently per anatomical origin (face, wrist, arm pose) and scale by sx
        lips_z = z[:, :, :40, :]
        lips_z_ctr = (lips_z * l_nz).sum(dim=(1, 2), keepdim=True) / cnt_safe
        lips_z_c = torch.where(l_nz, lips_z - lips_z_ctr, torch.zeros_like(lips_z))

        h_nz = nz[:, :, 40:61, :]
        hand_z = z[:, :, 40:61, :]
        hand_z_c = torch.where(h_nz, hand_z - hand_z[:, :, :1, :], torch.zeros_like(hand_z))

        p_nz = nz[:, :, 61:66, :]
        pose_z = z[:, :, 61:66, :]
        p_cnt = p_nz.sum(dim=(1, 2), keepdim=True).clamp(min=1)
        pose_z_ctr = (pose_z * p_nz).sum(dim=(1, 2), keepdim=True) / p_cnt
        pose_z_c = torch.where(p_nz, pose_z - pose_z_ctr, torch.zeros_like(pose_z))

        z_can = (torch.cat([lips_z_c, hand_z_c, pose_z_c], dim=2) * sx).clamp(-3.5, 3.5)
        return torch.cat([xy_can, z_can], dim=-1)

    def extract_embedding_from_aligned(self, x_c, valid_mask=None):
        B, T, _, _ = x_c.shape
        lips = x_c[:, :, :40, :3]
        hand = x_c[:, :, 40:61, :3]
        pose = x_c[:, :, 61:66, :3]

        lips_ok = lips.abs().sum(dim=(2, 3)) > 1e-6
        hand_ok = hand.abs().sum(dim=(2, 3)) > 1e-6
        pose_ok = pose.abs().sum(dim=(2, 3)) > 1e-6

        lips_m = lips.abs().sum(dim=-1, keepdim=True) > 1e-6
        hand_m = hand.abs().sum(dim=-1, keepdim=True) > 1e-6
        pose_m = pose.abs().sum(dim=-1, keepdim=True) > 1e-6

        lips_v, _ = self._safe_diff(lips, lips_m)
        hand_v, hand_vm = self._safe_diff(hand, hand_m)
        hand_a, _ = self._safe_diff(hand_v, hand_vm)
        pose_v, pose_vm = self._safe_diff(pose, pose_m)
        pose_a, _ = self._safe_diff(pose_v, pose_vm)

        wrist = hand[:, :, :1, :]
        palm = torch.linalg.norm(hand[:, :, 9, :2] - hand[:, :, 0, :2], dim=-1, keepdim=True).clamp(min=0.03)
        hand_rel = torch.where(hand_m, (hand - wrist) / palm.unsqueeze(-1), torch.zeros_like(hand))
        hand_bones = torch.where(hand_m, (hand - hand[:, :, self.hand_parents, :]) / palm.unsqueeze(-1), torch.zeros_like(hand))

        tips = hand[:, :, self.tip_idxs, :2]
        mcps = hand[:, :, self.mcp_idxs, :2]
        ext = torch.linalg.norm(tips - wrist[..., :2], dim=-1) / palm
        curl = torch.linalg.norm(tips - mcps, dim=-1) / palm
        pairs = torch.linalg.norm(tips[:, :, self.pair_a, :] - tips[:, :, self.pair_b, :], dim=-1) / palm
        intr_20 = torch.where(
            hand_ok.unsqueeze(-1),
            torch.cat([ext, curl, pairs], dim=-1).clamp(0.0, 5.0),
            torch.zeros(B, T, 20, device=x_c.device, dtype=x_c.dtype),
        )

        lips_center_xy = lips[:, :, :, :2].mean(dim=2)
        w2l_xy = torch.where(
            (lips_ok & hand_ok).unsqueeze(-1),
            (hand[:, :, 0, :2] - lips_center_xy).clamp(-3.5, 3.5),
            torch.zeros(B, T, 2, device=x_c.device, dtype=x_c.dtype),
        )

        f_lips = torch.cat([lips.reshape(B, T, 120), lips_v.reshape(B, T, 120)], dim=-1)
        f_hand = torch.cat(
            [hand.reshape(B, T, 63), hand_rel.reshape(B, T, 63), hand_v.reshape(B, T, 63), hand_a.reshape(B, T, 63), hand_bones.reshape(B, T, 63), intr_20],
            dim=-1,
        )
        f_pose = torch.cat([pose.reshape(B, T, 15), pose_v.reshape(B, T, 15), pose_a.reshape(B, T, 15), w2l_xy], dim=-1)

        e_lips = torch.where(lips_ok.unsqueeze(-1), self.lips_stem(f_lips), self.empty_lips.view(1, 1, -1))
        e_hand = torch.where(hand_ok.unsqueeze(-1), self.hand_stem(f_hand), self.empty_hand.view(1, 1, -1))
        e_pose = torch.where(pose_ok.unsqueeze(-1), self.pose_stem(f_pose), self.empty_pose.view(1, 1, -1))

        rw = F.softmax(self.region_logits, dim=0) * 3.0
        h = self.fuse_proj(torch.cat([e_lips * rw[0], e_hand * rw[1], e_pose * rw[2]], dim=-1))
        if valid_mask is not None:
            h = h * valid_mask.unsqueeze(-1).to(h.dtype)
        for blk in self.blocks:
            h = blk(h, valid_mask=valid_mask)
        h = self.out_norm(h)

        attn_scores = self.attn_pool(h)
        if valid_mask is not None:
            attn_scores = attn_scores.masked_fill(~valid_mask.unsqueeze(-1), -1e4)
        attn_w = F.softmax(attn_scores, dim=1)
        h_attn = (h * attn_w).sum(dim=1)
        if valid_mask is not None:
            m_f = valid_mask.unsqueeze(-1).to(h.dtype)
            h_mean = (h * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)
        else:
            h_mean = h.mean(dim=1)

        feat = self.head_norm(torch.cat([h_attn, h_mean], dim=-1))
        feat_n = F.normalize(self.head_drop(feat), dim=-1)
        w_n = F.normalize(self.cos_weight, dim=-1)
        scale = self.logit_scale.exp().clamp(max=32.0)
        logits = scale * (feat_n @ w_n.t())
        return logits, feat

    def forward_from_aligned(self, x_c, valid_mask=None):
        logits, _ = self.extract_embedding_from_aligned(x_c, valid_mask=valid_mask)
        return logits

    def extract_embedding(self, x_66_3, valid_mask=None):
        x_c = self._canonical_align_3d(x_66_3)
        return self.extract_embedding_from_aligned(x_c, valid_mask=valid_mask)

    def forward(self, x_66_3, valid_mask=None):
        logits, _ = self.extract_embedding(x_66_3, valid_mask=valid_mask)
        return logits


class GISLR3DDataset(Dataset):
    def __init__(self, X_xyz, y, non_empty_idxs, augment=False):
        self.X = X_xyz
        self.y = y
        self.non_empty = non_empty_idxs
        self.augment = augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        seq = self.X[idx].copy()
        mask = self.non_empty[idx] != -1
        if not np.any(mask):
            mask[0] = True
        if self.augment:
            valid_n = int(mask.sum())
            if valid_n >= 10 and random.random() < 0.70:
                rate = random.uniform(0.75, 1.30)
                new_n = int(np.clip(round(valid_n * rate), 6, 64))
                src_idx = np.linspace(0, valid_n - 1, new_n).astype(int)
                seq_new = np.zeros_like(seq)
                seq_new[:new_n] = seq[src_idx]
                seq = seq_new
                mask = np.zeros(64, dtype=bool)
                mask[:new_n] = True
            nz = np.any(seq != 0.0, axis=-1, keepdims=True)
            if np.any(nz):
                sx = random.uniform(0.85, 1.18)
                sy = random.uniform(0.85, 1.18)
                ang = random.uniform(-0.20, 0.20)
                c, s = math.cos(ang), math.sin(ang)
                ctr = np.array([0.5, 0.5, 0.0], dtype=np.float32)
                centered = seq - ctr
                rx = centered[..., 0] * c - centered[..., 1] * s
                ry = centered[..., 0] * s + centered[..., 1] * c
                aug = np.stack([rx * sx + 0.5, ry * sy + 0.5, centered[..., 2]], axis=-1).astype(np.float32)
                # Slight hand+pose relative offset vs lips (simulates posture/camera angle shift)
                if random.random() < 0.45:
                    aug[:, 40:, 0] += random.uniform(-0.025, 0.025)
                    aug[:, 40:, 1] += random.uniform(-0.025, 0.025)
                if random.random() < 0.50:
                    aug[..., :2] += np.random.normal(0.0, 0.004, size=aug[..., :2].shape).astype(np.float32)
                seq = np.where(nz, aug, 0.0)
            if mask.sum() >= 10 and random.random() < 0.45:
                drop_p = random.uniform(0.05, 0.20)
                keep = (np.random.rand(64) > drop_p) & mask
                if keep.sum() >= 5:
                    mask = keep
        return torch.from_numpy(seq), torch.from_numpy(mask), int(self.y[idx])


def update_ema(ema_model, model, decay=0.995):
    with torch.no_grad():
        for pe, p in zip(ema_model.parameters(), model.parameters()):
            pe.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for be, b in zip(ema_model.buffers(), model.buffers()):
            if b.is_floating_point():
                be.data.mul_(decay).add_(b.data, alpha=1.0 - decay)
            else:
                be.data.copy_(b.data)


@torch.no_grad()
def refresh_bn_with_mask(model, loader, device, max_batches=30):
    was_training = model.training
    bn_layers = [m for m in model.modules() if isinstance(m, nn.BatchNorm1d)]
    if not bn_layers:
        return
    model.eval()
    for m in bn_layers:
        m.reset_running_stats()
        m.momentum = None
        m.train()
    for bi, (x, m, _) in enumerate(loader):
        if bi >= max_batches:
            break
        x, m = x.to(device, non_blocking=True), m.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            model(x, valid_mask=m)
    for m in bn_layers:
        m.momentum = 0.1
    model.train(was_training)


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    c1, c5, tot = 0, 0, 0
    loss_sum = 0.0
    for x, m, y in loader:
        x, m, y = x.to(device, non_blocking=True), m.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            lg = model(x, valid_mask=m)
            loss = F.cross_entropy(lg, y)
        loss_sum += float(loss.item()) * len(y)
        pred5 = lg.topk(5, dim=-1).indices
        c1 += int((pred5[:, 0] == y).sum().item())
        c5 += int((pred5 == y.unsqueeze(-1)).any(dim=-1).sum().item())
        tot += len(y)
    return {
        "loss": round(loss_sum / max(1, tot), 4),
        "top1": round(100.0 * c1 / max(1, tot), 2),
        "top5": round(100.0 * c5 / max(1, tot), 2),
    }


def build_optimizer(model, lr=1.2e-3, weight_decay=0.03):
    decay, no_decay = [], []
    no_decay_names = ("bias", "cos_weight", "logit_scale", "region_logits", "empty_", "A_log", ".D")
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or any(tok in name for tok in no_decay_names):
            no_decay.append(param)
        else:
            decay.append(param)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
    )


def main():
    set_seed(42)
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 80, flush=True)
    print(f"🚀 SignMamba-ASL v2 250-Class Isolated Training (Google GISLR 3D) | {device}", flush=True)
    if device.type == "cuda":
        print(f"• GPU: {torch.cuda.get_device_name(0)}", flush=True)
    print("=" * 80, flush=True)

    x_train_cands = list(Path("/kaggle/input").rglob("X_train.npy"))
    if not x_train_cands:
        raise FileNotFoundError("X_train.npy not found under /kaggle/input")
    gislr_root = x_train_cands[0].parent
    meta_csv = list(Path("/kaggle/input").rglob("extended_train.csv"))[0]
    signs = sorted(pd.read_csv(meta_csv, usecols=["sign"])["sign"].unique().tolist())
    label_map = {s: i for i, s in enumerate(signs)}

    X_train = np.nan_to_num(np.load(gislr_root / "X_train.npy")[..., :3].astype(np.float32), nan=0.0)
    y_train = np.load(gislr_root / "y_train.npy").astype(np.int64)
    ne_train = np.load(gislr_root / "NON_EMPTY_FRAME_IDXS_TRAIN.npy").astype(np.float32)
    X_val = np.nan_to_num(np.load(gislr_root / "X_val.npy")[..., :3].astype(np.float32), nan=0.0)
    y_val = np.load(gislr_root / "y_val.npy").astype(np.int64)
    ne_val = np.load(gislr_root / "NON_EMPTY_FRAME_IDXS_VAL.npy").astype(np.float32)
    print(f"• Train: {X_train.shape} | Val (participant-disjoint): {X_val.shape}", flush=True)

    train_loader = DataLoader(
        GISLR3DDataset(X_train, y_train, ne_train, augment=True),
        batch_size=128,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        GISLR3DDataset(X_val, y_val, ne_val, augment=False),
        batch_size=256,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )
    bn_loader = DataLoader(
        GISLR3DDataset(X_train, y_train, ne_train, augment=True),
        batch_size=128,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )

    model = SignMambaASL250v2(num_classes=len(signs), d_model=324, num_layers=4, num_heads=6, dropout=0.20, drop_path_rate=0.15).to(device)
    ema_model = SignMambaASL250v2(num_classes=len(signs), d_model=324, num_layers=4, num_heads=6, dropout=0.20, drop_path_rate=0.15).to(device)
    ema_model.load_state_dict(model.state_dict())
    n_params = sum(p.numel() for p in model.parameters())
    print(f"• SignMambaASL250v2 Params: {n_params:,}", flush=True)

    epochs = 50
    opt = build_optimizer(model, lr=1.2e-3, weight_decay=0.03)
    tot_steps = epochs * len(train_loader)
    warm = 3 * len(train_loader)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda st: (st + 1) / max(1, warm)
        if st < warm
        else max(0.02, 0.5 * (1.0 + math.cos(math.pi * (st - warm) / max(1, tot_steps - warm)))),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    out_dir = Path("/kaggle/working")
    (out_dir / "gislr_250_labels.json").write_text(json.dumps(label_map, indent=2))

    best_top1 = 0.0
    best_top5 = 0.0
    best_epoch = 0
    best_source = "RAW"
    history = []

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss, tr_n = 0.0, 0
        for x, m, y in train_loader:
            x, m, y = x.to(device, non_blocking=True), m.to(device, non_blocking=True), y.to(device, non_blocking=True)
            use_mix = random.random() < 0.30
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                x_c = model._canonical_align_3d(x)
                if use_mix:
                    lam = float(np.random.beta(0.3, 0.3))
                    perm = torch.randperm(x_c.size(0), device=device)
                    x_c = lam * x_c + (1.0 - lam) * x_c[perm]
                    m_mix = m | m[perm]
                    y_b = y[perm]
                    lg = model.forward_from_aligned(x_c, valid_mask=m_mix)
                    loss = lam * F.cross_entropy(lg, y, label_smoothing=0.12) + (1.0 - lam) * F.cross_entropy(
                        lg, y_b, label_smoothing=0.12
                    )
                else:
                    lg = model.forward_from_aligned(x_c, valid_mask=m)
                    loss = F.cross_entropy(lg, y, label_smoothing=0.12)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            scaler.step(opt)
            scaler.update()
            sched.step()
            update_ema(ema_model, model, decay=0.995)
            tr_loss += float(loss.item()) * len(y)
            tr_n += len(y)

        val_raw = evaluate(model, val_loader, device)
        refresh_bn_with_mask(ema_model, bn_loader, device, max_batches=25)
        val_ema = evaluate(ema_model, val_loader, device)
        use_ema = val_ema["top1"] >= val_raw["top1"]
        val = val_ema if use_ema else val_raw
        src = "EMA" if use_ema else "RAW"
        dt = time.time() - t0
        row = {
            "epoch": ep,
            "train_loss": round(tr_loss / max(1, tr_n), 4),
            "val_loss": val["loss"],
            "val_top1": val["top1"],
            "val_top5": val["top5"],
            "raw_top1": val_raw["top1"],
            "ema_top1": val_ema["top1"],
            "source": src,
            "time_sec": round(dt, 1),
        }
        history.append(row)
        print(
            f"Ep {ep:02d}/{epochs} [{dt:.1f}s {src}] | TrLoss={row['train_loss']:.4f} | "
            f"ValTop1={val['top1']:.2f}% (raw={val_raw['top1']:.2f}% ema={val_ema['top1']:.2f}%) ValTop5={val['top5']:.2f}%",
            flush=True,
        )
        if val["top1"] > best_top1:
            best_top1 = val["top1"]
            best_top5 = max(best_top5, val["top5"])
            best_epoch = ep
            best_source = src
            best_state = ema_model.state_dict() if use_ema else model.state_dict()
            torch.save(
                {
                    "epoch": ep,
                    "arch": "SignMambaASL250v2",
                    "d_model": 324,
                    "num_layers": 4,
                    "num_heads": 6,
                    "num_classes": len(signs),
                    "param_count": n_params,
                    "val_top1": val["top1"],
                    "val_top5": val["top5"],
                    "source": src,
                    "label_map": label_map,
                    "model_state_dict": best_state,
                },
                out_dir / "best_signmamba_asl_250_v2.pt",
            )
            print(f"   ★ Saved best GISLR-250 v2 checkpoint (Top1={val['top1']:.2f}%, Top5={val['top5']:.2f}%)", flush=True)

    report = {
        "dataset": "Google GISLR (markwijkhuizen/gislr-dataset-public, participant-disjoint)",
        "arch": "SignMambaASL250v2 (3D Canonical Lip-Box + Accel + DropPath + Cosine Head + EMA)",
        "num_classes": len(signs),
        "train_samples": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "param_count": int(n_params),
        "best_epoch": best_epoch,
        "best_source": best_source,
        "best_val_top1": best_top1,
        "best_val_top5": best_top5,
        "total_time_sec": round(time.time() - t_start, 1),
        "history": history,
    }
    (out_dir / "gislr_250_v2_report.json").write_text(json.dumps(report, indent=2))
    print("=" * 80, flush=True)
    print(f"🏆 COMPLETE | Best Val Top-1: {best_top1:.2f}% | Best Val Top-5: {best_top5:.2f}% (Epoch {best_epoch}, {best_source})", flush=True)
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()
