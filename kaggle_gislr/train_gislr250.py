"""
SignMamba-ASL 250-Class Isolated Sign Language Training (Google GISLR, 94,477 Clips)
===================================================================================
Trains SignMambaASL250 (Multi-Region Spatial Stems + Chunked Mamba-2 SSD + Depthwise Conv +
RoPE Attention + Biomechanical Hand Kinematics + EMA + Mixup) on participant-disjoint GISLR.
Zero-skew parity: standardization buffers (lips/hand/pose mean & std) and kinematic transforms
live inside the saved PyTorch module so local MediaPipe inference matches training identically.
"""

import json
import math
import os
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


class ChunkedMamba2SSD(nn.Module):
    def __init__(self, d_model=288, d_state=16, d_conv=4, expand=2, chunk_size=16):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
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
    def __init__(self, d_model=288, num_heads=6, dropout=0.15):
        super().__init__()
        self.d_model = d_model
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
    def __init__(self, d_model=288, kernel_size=7, dropout=0.15):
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
    def __init__(self, d_model=288, num_heads=6, d_state=16, chunk_size=16, dropout=0.15):
        super().__init__()
        self.mamba = ChunkedMamba2SSD(d_model=d_model, d_state=d_state, chunk_size=chunk_size)
        self.tconv = DepthwiseTemporalConv(d_model=d_model, kernel_size=7, dropout=dropout)
        self.attn = RoPESelfAttention(d_model=d_model, num_heads=num_heads, dropout=dropout)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn_in = nn.Linear(d_model, d_model * 4, bias=False)
        self.ffn_out = nn.Linear(d_model * 2, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, valid_mask=None):
        h = self.mamba(x)
        h = self.tconv(h, valid_mask=valid_mask)
        h = self.attn(h, valid_mask=valid_mask)
        u, v = self.ffn_in(self.ffn_norm(h)).chunk(2, dim=-1)
        h = h + self.drop(self.ffn_out(F.silu(u) * v))
        if valid_mask is not None:
            h = h * valid_mask.unsqueeze(-1).to(h.dtype)
        return h


class SignMambaASL250(nn.Module):
    """
    250-Class Isolated ASL Classifier on 66 GISLR landmarks (40 Lips + 21 DomHand + 5 ArmPose).
    """

    def __init__(
        self,
        num_classes=250,
        d_model=288,
        num_layers=3,
        num_heads=6,
        lips_mean=None,
        lips_std=None,
        hand_mean=None,
        hand_std=None,
        pose_mean=None,
        pose_std=None,
        dropout=0.20,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.d_model = d_model
        self.num_layers = num_layers

        self.register_buffer("lips_mean", torch.zeros(40, 2) if lips_mean is None else torch.as_tensor(lips_mean, dtype=torch.float32))
        self.register_buffer("lips_std", torch.ones(40, 2) if lips_std is None else torch.as_tensor(lips_std, dtype=torch.float32))
        self.register_buffer("hand_mean", torch.zeros(21, 2) if hand_mean is None else torch.as_tensor(hand_mean, dtype=torch.float32))
        self.register_buffer("hand_std", torch.ones(21, 2) if hand_std is None else torch.as_tensor(hand_std, dtype=torch.float32))
        self.register_buffer("pose_mean", torch.zeros(5, 2) if pose_mean is None else torch.as_tensor(pose_mean, dtype=torch.float32))
        self.register_buffer("pose_std", torch.ones(5, 2) if pose_std is None else torch.as_tensor(pose_std, dtype=torch.float32))
        self.register_buffer("hand_parents", torch.tensor(HAND_PARENTS, dtype=torch.long))
        self.register_buffer("tip_idxs", torch.tensor(TIP_IDXS, dtype=torch.long))
        self.register_buffer("mcp_idxs", torch.tensor(MCP_IDXS, dtype=torch.long))
        self.register_buffer("pair_a", torch.tensor(PAIR_A, dtype=torch.long))
        self.register_buffer("pair_b", torch.tensor(PAIR_B, dtype=torch.long))

        # Region feature dimensions:
        # lips: pos(80) + vel(80) = 160
        # hand: norm_pos(42) + wrist_rel(42) + vel(42) + bones(42) + intrinsic_dists(20) = 188
        # pose: norm_pos(10) + vel(10) + wrist_to_lips(2) = 22
        d_reg = d_model // 3  # 96 * 3 = 288
        self.lips_stem = nn.Sequential(nn.Linear(160, d_reg), nn.LayerNorm(d_reg), nn.GELU(), nn.Linear(d_reg, d_reg), nn.LayerNorm(d_reg))
        self.hand_stem = nn.Sequential(nn.Linear(188, d_reg), nn.LayerNorm(d_reg), nn.GELU(), nn.Linear(d_reg, d_reg), nn.LayerNorm(d_reg))
        self.pose_stem = nn.Sequential(nn.Linear(22, d_reg), nn.LayerNorm(d_reg), nn.GELU(), nn.Linear(d_reg, d_reg), nn.LayerNorm(d_reg))
        self.region_logits = nn.Parameter(torch.zeros(3))
        self.empty_lips = nn.Parameter(torch.zeros(d_reg))
        self.empty_hand = nn.Parameter(torch.zeros(d_reg))
        self.empty_pose = nn.Parameter(torch.zeros(d_reg))

        self.fuse_proj = nn.Sequential(nn.Linear(d_model, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.blocks = nn.ModuleList(
            [HybridMambaConformerBlock(d_model=d_model, num_heads=num_heads, dropout=dropout) for _ in range(num_layers)]
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.attn_pool = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.Tanh(), nn.Linear(d_model // 2, 1))
        self.head_norm = nn.LayerNorm(d_model * 2)
        self.head_drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model * 2, num_classes)

    def _safe_vel(self, seq):
        # seq: (B, T, J, 2)
        v = torch.zeros_like(seq)
        present = seq.abs().sum(dim=-1, keepdim=True) > 1e-6
        both = present[:, 1:] & present[:, :-1]
        v[:, 1:] = torch.where(both, seq[:, 1:] - seq[:, :-1], torch.zeros_like(seq[:, 1:]))
        return v.clamp(-4.0, 4.0)

    def extract_embedding(self, x_66_2, valid_mask=None):
        """x_66_2: (B, T, 66, 2), valid_mask: (B, T) bool -> (logits, feat_576)."""
        B, T, _, _ = x_66_2.shape
        lips_raw = x_66_2[:, :, :40, :2]
        hand_raw = x_66_2[:, :, 40:61, :2]
        pose_raw = x_66_2[:, :, 61:66, :2]

        lips_ok = (lips_raw.abs().sum(dim=(2, 3), keepdim=False) > 1e-6)
        hand_ok = (hand_raw.abs().sum(dim=(2, 3), keepdim=False) > 1e-6)
        pose_ok = (pose_raw.abs().sum(dim=(2, 3), keepdim=False) > 1e-6)

        lips_m = (lips_raw.abs().sum(dim=-1, keepdim=True) > 1e-6)
        hand_m = (hand_raw.abs().sum(dim=-1, keepdim=True) > 1e-6)
        pose_m = (pose_raw.abs().sum(dim=-1, keepdim=True) > 1e-6)

        lips_n = torch.where(lips_m, (lips_raw - self.lips_mean) / self.lips_std.clamp(min=1e-4), torch.zeros_like(lips_raw))
        hand_n = torch.where(hand_m, (hand_raw - self.hand_mean) / self.hand_std.clamp(min=1e-4), torch.zeros_like(hand_raw))
        pose_n = torch.where(pose_m, (pose_raw - self.pose_mean) / self.pose_std.clamp(min=1e-4), torch.zeros_like(pose_raw))

        # Velocities
        lips_v = self._safe_vel(lips_n)
        hand_v = self._safe_vel(hand_n)
        pose_v = self._safe_vel(pose_n)

        # Intrinsic hand geometry (scale-invariant)
        wrist = hand_raw[:, :, :1, :]
        palm = torch.linalg.norm(hand_raw[:, :, 9, :] - hand_raw[:, :, 0, :], dim=-1, keepdim=True).clamp(min=0.03)  # (B, T, 1)
        hand_rel = torch.where(hand_m, (hand_raw - wrist) / palm.unsqueeze(-1), torch.zeros_like(hand_raw))
        hand_bones = torch.where(hand_m, (hand_raw - hand_raw[:, :, self.hand_parents, :]) / palm.unsqueeze(-1), torch.zeros_like(hand_raw))

        tips = hand_raw[:, :, self.tip_idxs, :]  # (B, T, 5, 2)
        mcps = hand_raw[:, :, self.mcp_idxs, :]
        ext = torch.linalg.norm(tips - wrist, dim=-1) / palm
        curl = torch.linalg.norm(tips - mcps, dim=-1) / palm
        pairs = torch.linalg.norm(tips[:, :, self.pair_a, :] - tips[:, :, self.pair_b, :], dim=-1) / palm
        intr_20 = torch.where(hand_ok.unsqueeze(-1), torch.cat([ext, curl, pairs], dim=-1).clamp(0.0, 5.0), torch.zeros(B, T, 20, device=x_66_2.device, dtype=x_66_2.dtype))

        # Wrist-to-lips center spatial relation
        lips_center = lips_n.mean(dim=2)
        hand_wrist = hand_n[:, :, 0, :]
        w2l = torch.where((lips_ok & hand_ok).unsqueeze(-1), (hand_wrist - lips_center).clamp(-5.0, 5.0), torch.zeros(B, T, 2, device=x_66_2.device, dtype=x_66_2.dtype))

        f_lips = torch.cat([lips_n.reshape(B, T, 80), lips_v.reshape(B, T, 80)], dim=-1)
        f_hand = torch.cat([hand_n.reshape(B, T, 42), hand_rel.reshape(B, T, 42), hand_v.reshape(B, T, 42), hand_bones.reshape(B, T, 42), intr_20], dim=-1)
        f_pose = torch.cat([pose_n.reshape(B, T, 10), pose_v.reshape(B, T, 10), w2l], dim=-1)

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
        logits = self.classifier(self.head_drop(feat))
        return logits, feat

    def forward(self, x_66_2, valid_mask=None):
        logits, _ = self.extract_embedding(x_66_2, valid_mask=valid_mask)
        return logits


class GISLRDataset(Dataset):
    def __init__(self, X_xy, y, non_empty_idxs, augment=False):
        self.X = X_xy
        self.y = y
        self.non_empty = non_empty_idxs
        self.augment = augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        seq = self.X[idx].copy()  # (64, 66, 2)
        ne = self.non_empty[idx]
        mask = (ne != -1)
        if not np.any(mask):
            mask[0] = True

        if self.augment:
            valid_n = int(mask.sum())
            # 1. Temporal speed/crop resample on valid prefix
            if valid_n >= 10 and random.random() < 0.70:
                rate = random.uniform(0.75, 1.30)
                new_n = int(np.clip(round(valid_n * rate), 6, 64))
                src_idx = np.linspace(0, valid_n - 1, new_n).astype(int)
                seq_new = np.zeros_like(seq)
                seq_new[:new_n] = seq[src_idx]
                seq = seq_new
                mask = np.zeros(64, dtype=bool)
                mask[:new_n] = True

            # 2. 2D similarity transform (scale, slight rotation, translation) on nonzero coordinates
            nz = np.any(seq != 0.0, axis=-1, keepdims=True)
            if np.any(nz):
                sc = random.uniform(0.88, 1.14)
                ang = random.uniform(-0.18, 0.18)
                dx = random.uniform(-0.06, 0.06)
                dy = random.uniform(-0.06, 0.06)
                c, s = math.cos(ang), math.sin(ang)
                ctr = np.array([0.5, 0.5], dtype=np.float32)
                centered = seq - ctr
                rx = centered[..., 0] * c - centered[..., 1] * s
                ry = centered[..., 0] * s + centered[..., 1] * c
                aug_seq = np.stack([rx * sc + 0.5 + dx, ry * sc + 0.5 + dy], axis=-1).astype(np.float32)
                if random.random() < 0.5:
                    aug_seq += np.random.normal(0.0, 0.004, size=aug_seq.shape).astype(np.float32)
                seq = np.where(nz, aug_seq, 0.0)

            # 3. Random frame dropout (simulate MediaPipe occlusion)
            if mask.sum() >= 10 and random.random() < 0.50:
                drop_p = random.uniform(0.05, 0.22)
                keep = (np.random.rand(64) > drop_p) & mask
                if keep.sum() >= 5:
                    mask = keep

        return torch.from_numpy(seq), torch.from_numpy(mask), int(self.y[idx])


def compute_region_stats(X_xy):
    def _stats(sl):
        sub = X_xy[:, :, sl, :2].reshape(-1, sl.stop - sl.start, 2)
        mean = np.zeros((sl.stop - sl.start, 2), dtype=np.float32)
        std = np.ones((sl.stop - sl.start, 2), dtype=np.float32)
        for j in range(sub.shape[1]):
            for d in range(2):
                vals = sub[:, j, d]
                nz = vals[vals != 0.0]
                if len(nz) > 10:
                    mean[j, d] = float(nz.mean())
                    std[j, d] = max(float(nz.std()), 0.02)
        return mean, std

    lm, ls = _stats(slice(0, 40))
    hm, hs = _stats(slice(40, 61))
    pm, ps = _stats(slice(61, 66))
    return lm, ls, hm, hs, pm, ps


def update_ema(ema_model, model, decay=0.995):
    with torch.no_grad():
        for p_e, p in zip(ema_model.parameters(), model.parameters()):
            p_e.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    correct1, correct5, total = 0, 0, 0
    loss_sum = 0.0
    for x, m, y in loader:
        x, m, y = x.to(device), m.to(device), y.to(device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            lg = model(x, valid_mask=m)
            loss = F.cross_entropy(lg, y)
        loss_sum += float(loss.item()) * len(y)
        pred5 = lg.topk(5, dim=-1).indices
        correct1 += int((pred5[:, 0] == y).sum().item())
        correct5 += int((pred5 == y.unsqueeze(-1)).any(dim=-1).sum().item())
        total += len(y)
    return {
        "loss": round(loss_sum / max(1, total), 4),
        "top1": round(100.0 * correct1 / max(1, total), 2),
        "top5": round(100.0 * correct5 / max(1, total), 2),
    }


def main():
    set_seed(42)
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 80, flush=True)
    print(f"🚀 SignMamba-ASL 250-Class Isolated Training (Google GISLR) | {device}", flush=True)
    if device.type == "cuda":
        print(f"• GPU: {torch.cuda.get_device_name(0)}", flush=True)
    print("=" * 80, flush=True)

    x_train_cands = list(Path("/kaggle/input").rglob("X_train.npy"))
    if not x_train_cands:
        all_inp = [str(p) for p in Path("/kaggle/input").rglob("*")]
        raise FileNotFoundError(f"X_train.npy not found under /kaggle/input; saw: {all_inp[:25]}")
    gislr_root = x_train_cands[0].parent

    meta_cands = list(Path("/kaggle/input").rglob("extended_train.csv"))
    if not meta_cands:
        raise FileNotFoundError("extended_train.csv not found under /kaggle/input")
    meta_csv = meta_cands[0]
    df_meta = pd.read_csv(meta_csv, usecols=["sign"])
    signs = sorted(df_meta["sign"].unique().tolist())
    assert len(signs) == 250, f"Expected 250 signs, found {len(signs)}"
    label_map = {s: i for i, s in enumerate(signs)}

    X_train = np.load(gislr_root / "X_train.npy")[..., :2].astype(np.float32)
    y_train = np.load(gislr_root / "y_train.npy").astype(np.int64)
    ne_train = np.load(gislr_root / "NON_EMPTY_FRAME_IDXS_TRAIN.npy").astype(np.float32)

    X_val = np.load(gislr_root / "X_val.npy")[..., :2].astype(np.float32)
    y_val = np.load(gislr_root / "y_val.npy").astype(np.int64)
    ne_val = np.load(gislr_root / "NON_EMPTY_FRAME_IDXS_VAL.npy").astype(np.float32)

    print(f"• Train: {X_train.shape} | Val (participant-disjoint): {X_val.shape}", flush=True)
    lm, ls, hm, hs, pm, ps = compute_region_stats(X_train)

    train_loader = DataLoader(
        GISLRDataset(X_train, y_train, ne_train, augment=True),
        batch_size=128,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        GISLRDataset(X_val, y_val, ne_val, augment=False),
        batch_size=256,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    model = SignMambaASL250(
        num_classes=250, d_model=288, num_layers=3, num_heads=6,
        lips_mean=lm, lips_std=ls, hand_mean=hm, hand_std=hs, pose_mean=pm, pose_std=ps, dropout=0.20,
    ).to(device)
    ema_model = SignMambaASL250(
        num_classes=250, d_model=288, num_layers=3, num_heads=6,
        lips_mean=lm, lips_std=ls, hand_mean=hm, hand_std=hs, pose_mean=pm, pose_std=ps, dropout=0.20,
    ).to(device)
    ema_model.load_state_dict(model.state_dict())

    n_params = sum(p.numel() for p in model.parameters())
    print(f"• SignMambaASL250 Params: {n_params:,}", flush=True)

    epochs = 45
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.03)
    total_steps = epochs * len(train_loader)
    warmup_steps = 3 * len(train_loader)

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / max(1, warmup_steps)
        prog = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.02, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    out_dir = Path("/kaggle/working")
    (out_dir / "gislr_250_labels.json").write_text(json.dumps(label_map, indent=2))

    best_top1 = 0.0
    best_top5 = 0.0
    best_epoch = 0
    history = []

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss, tr_n = 0.0, 0
        for x, m, y in train_loader:
            x, m, y = x.to(device, non_blocking=True), m.to(device, non_blocking=True), y.to(device, non_blocking=True)
            use_mix = random.random() < 0.30
            if use_mix:
                lam = np.random.beta(0.3, 0.3)
                perm = torch.randperm(x.size(0), device=device)
                x = lam * x + (1.0 - lam) * x[perm]
                m = m | m[perm]
                y_b = y[perm]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                lg = model(x, valid_mask=m)
                if use_mix:
                    loss = lam * F.cross_entropy(lg, y, label_smoothing=0.15) + (1.0 - lam) * F.cross_entropy(lg, y_b, label_smoothing=0.15)
                else:
                    loss = F.cross_entropy(lg, y, label_smoothing=0.15)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            update_ema(ema_model, model, decay=0.995)

            tr_loss += float(loss.item()) * len(y)
            tr_n += len(y)

        val_raw = evaluate(model, val_loader, device)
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
            "source": src,
            "time_sec": round(dt, 1),
        }
        history.append(row)
        print(
            f"Ep {ep:02d}/{epochs} [{dt:.1f}s {src}] | TrLoss={row['train_loss']:.4f} | "
            f"ValTop1={row['val_top1']:.2f}% ValTop5={row['val_top5']:.2f}%",
            flush=True,
        )

        if val["top1"] > best_top1:
            best_top1 = val["top1"]
            best_top5 = max(best_top5, val["top5"])
            best_epoch = ep
            best_state = ema_model.state_dict() if use_ema else model.state_dict()
            torch.save(
                {
                    "epoch": ep,
                    "arch": "SignMambaASL250",
                    "d_model": 288,
                    "num_layers": 3,
                    "num_heads": 6,
                    "num_classes": 250,
                    "param_count": n_params,
                    "val_top1": val["top1"],
                    "val_top5": val["top5"],
                    "label_map": label_map,
                    "model_state_dict": best_state,
                },
                out_dir / "best_signmamba_asl_250.pt",
            )
            print(f"   ★ Saved best GISLR-250 checkpoint (Top1={val['top1']:.2f}%, Top5={val['top5']:.2f}%)", flush=True)

    report = {
        "dataset": "Google GISLR (markwijkhuizen/gislr-dataset-public, participant-disjoint)",
        "arch": "SignMambaASL250 (Lips+Hand+ArmPose + Kinematics + Chunked Mamba2SSD + RoPE + DWConv)",
        "num_classes": 250,
        "train_samples": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "param_count": int(n_params),
        "best_epoch": best_epoch,
        "best_val_top1": best_top1,
        "best_val_top5": best_top5,
        "total_time_sec": round(time.time() - t_start, 1),
        "history": history,
    }
    (out_dir / "gislr_250_report.json").write_text(json.dumps(report, indent=2))
    print("=" * 80, flush=True)
    print(f"🏆 COMPLETE | Best Val Top-1: {best_top1:.2f}% | Best Val Top-5: {best_top5:.2f}% (Epoch {best_epoch})", flush=True)
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()
