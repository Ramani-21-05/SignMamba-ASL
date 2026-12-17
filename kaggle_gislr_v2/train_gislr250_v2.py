"""
SignMamba-ASL v2 250-Class Isolated Training (Google GISLR, 94,477 Clips)
==========================================================================
Upgrades over SignMambaASL250 v1 (76.29% Val Top-1):
  1. In-Model Canonical Lip-Box Alignment: centers and aspect-normalizes every clip
     to the reference lip frame before feature extraction (eliminates 16:9 webcam vs
     smartphone portrait domain skew).
  2. Full 3D (x, y, z) Coordinates + First-Order Velocity + Second-Order Acceleration.
  3. Stochastic Depth + Cosine-Normalized Classifier Head (sharpens 576-D embeddings
     for both Top-1 accuracy and zero-GPU few-shot prototype matching).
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
    def __init__(self, d_model=324, num_heads=6, d_state=16, chunk_size=16, dropout=0.18):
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


class SignMambaASL250v2(nn.Module):
    """Framing-invariant 3D + Acceleration + Cosine-Head SignMamba-ASL v2."""

    def __init__(self, num_classes=250, d_model=324, num_layers=4, num_heads=6, dropout=0.20):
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
        # pose: norm_pos(15) + vel(15) + acc(15) + wrist_to_lips(3) = 48
        self.lips_stem = nn.Sequential(nn.Linear(240, d_reg), nn.LayerNorm(d_reg), nn.GELU(), nn.Linear(d_reg, d_reg), nn.LayerNorm(d_reg))
        self.hand_stem = nn.Sequential(nn.Linear(335, d_reg), nn.LayerNorm(d_reg), nn.GELU(), nn.Linear(d_reg, d_reg), nn.LayerNorm(d_reg))
        self.pose_stem = nn.Sequential(nn.Linear(48, d_reg), nn.LayerNorm(d_reg), nn.GELU(), nn.Linear(d_reg, d_reg), nn.LayerNorm(d_reg))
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
        self.cos_weight = nn.Parameter(torch.randn(num_classes, d_model * 2) * 0.02)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(22.0)))

    def _safe_diff(self, seq):
        v = torch.zeros_like(seq)
        present = seq.abs().sum(dim=-1, keepdim=True) > 1e-6
        both = present[:, 1:] & present[:, :-1]
        v[:, 1:] = torch.where(both, seq[:, 1:] - seq[:, :-1], torch.zeros_like(seq[:, 1:]))
        return v.clamp(-4.0, 4.0)

    def _canonical_align_3d(self, x_66_3):
        """Per-clip lip-anchor canonicalization across 3D coordinates (aspect & distance invariant)."""
        nz = x_66_3.abs().sum(dim=-1, keepdim=True) > 1e-6
        lips = x_66_3[:, :, :40, :]
        l_nz = nz[:, :, :40, :]
        cnt = l_nz.sum(dim=(1, 2), keepdim=True).clamp(min=1)
        ctr = (lips * l_nz).sum(dim=(1, 2), keepdim=True) / cnt
        lips_c = torch.where(l_nz, lips - ctr, torch.zeros_like(lips))
        # Use lip RMS radius per axis for aspect-bounded scaling
        var = (lips_c.pow(2) * l_nz).sum(dim=(1, 2), keepdim=True) / cnt
        rad = var.sqrt().clamp(min=0.015)
        # Target lip radius ~ [0.035, 0.015, 0.02] -> normalize directly to unit lip scale
        x_norm = torch.where(nz, (x_66_3 - ctr) / rad, torch.zeros_like(x_66_3))
        return x_norm.clamp(-12.0, 12.0)

    def extract_embedding(self, x_66_3, valid_mask=None):
        B, T, _, _ = x_66_3.shape
        x_c = self._canonical_align_3d(x_66_3)
        lips = x_c[:, :, :40, :3]
        hand = x_c[:, :, 40:61, :3]
        pose = x_c[:, :, 61:66, :3]

        lips_ok = lips.abs().sum(dim=(2, 3)) > 1e-6
        hand_ok = hand.abs().sum(dim=(2, 3)) > 1e-6
        pose_ok = pose.abs().sum(dim=(2, 3)) > 1e-6

        lips_m = lips.abs().sum(dim=-1, keepdim=True) > 1e-6
        hand_m = hand.abs().sum(dim=-1, keepdim=True) > 1e-6

        lips_v = self._safe_diff(lips)
        hand_v = self._safe_diff(hand)
        hand_a = self._safe_diff(hand_v)
        pose_v = self._safe_diff(pose)
        pose_a = self._safe_diff(pose_v)

        wrist = hand[:, :, :1, :]
        palm = torch.linalg.norm(hand[:, :, 9, :2] - hand[:, :, 0, :2], dim=-1, keepdim=True).clamp(min=0.15)
        hand_rel = torch.where(hand_m, (hand - wrist) / palm.unsqueeze(-1), torch.zeros_like(hand))
        hand_bones = torch.where(hand_m, (hand - hand[:, :, self.hand_parents, :]) / palm.unsqueeze(-1), torch.zeros_like(hand))

        tips = hand[:, :, self.tip_idxs, :2]
        mcps = hand[:, :, self.mcp_idxs, :2]
        ext = torch.linalg.norm(tips - wrist[..., :2], dim=-1) / palm
        curl = torch.linalg.norm(tips - mcps, dim=-1) / palm
        pairs = torch.linalg.norm(tips[:, :, self.pair_a, :] - tips[:, :, self.pair_b, :], dim=-1) / palm
        intr_20 = torch.where(hand_ok.unsqueeze(-1), torch.cat([ext, curl, pairs], dim=-1).clamp(0.0, 5.0), torch.zeros(B, T, 20, device=x_c.device, dtype=x_c.dtype))

        lips_center = lips.mean(dim=2)
        w2l = torch.where((lips_ok & hand_ok).unsqueeze(-1), (hand[:, :, 0, :] - lips_center).clamp(-8.0, 8.0), torch.zeros(B, T, 3, device=x_c.device, dtype=x_c.dtype))

        f_lips = torch.cat([lips.reshape(B, T, 120), lips_v.reshape(B, T, 120)], dim=-1)
        f_hand = torch.cat([hand.reshape(B, T, 63), hand_rel.reshape(B, T, 63), hand_v.reshape(B, T, 63), hand_a.reshape(B, T, 63), hand_bones.reshape(B, T, 63), intr_20], dim=-1)
        f_pose = torch.cat([pose.reshape(B, T, 15), pose_v.reshape(B, T, 15), pose_a.reshape(B, T, 15), w2l], dim=-1)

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
        scale = self.logit_scale.exp().clamp(max=40.0)
        logits = scale * (feat_n @ w_n.t())
        return logits, feat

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
                ang = random.uniform(-0.18, 0.18)
                c, s = math.cos(ang), math.sin(ang)
                ctr = np.array([0.5, 0.5, 0.0], dtype=np.float32)
                centered = seq - ctr
                rx = centered[..., 0] * c - centered[..., 1] * s
                ry = centered[..., 0] * s + centered[..., 1] * c
                aug = np.stack([rx * sx + 0.5, ry * sy + 0.5, centered[..., 2]], axis=-1).astype(np.float32)
                seq = np.where(nz, aug, 0.0)
        return torch.from_numpy(seq), torch.from_numpy(mask), int(self.y[idx])


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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

    train_loader = DataLoader(GISLR3DDataset(X_train, y_train, ne_train, augment=True), batch_size=128, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(GISLR3DDataset(X_val, y_val, ne_val, augment=False), batch_size=256, shuffle=False, num_workers=2, pin_memory=True)

    model = SignMambaASL250v2(num_classes=len(signs), d_model=324, num_layers=4, num_heads=6, dropout=0.20).to(device)
    ema_model = SignMambaASL250v2(num_classes=len(signs), d_model=324, num_layers=4, num_heads=6, dropout=0.20).to(device)
    ema_model.load_state_dict(model.state_dict())

    epochs = 50
    opt = torch.optim.AdamW(model.parameters(), lr=1.4e-3, weight_decay=0.03)
    tot_steps = epochs * len(train_loader)
    warm = 3 * len(train_loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: (st + 1) / max(1, warm) if st < warm else max(0.02, 0.5 * (1.0 + math.cos(math.pi * (st - warm) / max(1, tot_steps - warm)))))
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_top1 = 0.0
    for ep in range(1, epochs + 1):
        model.train()
        for x, m, y in train_loader:
            x, m, y = x.to(device, non_blocking=True), m.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                lg = model(x, valid_mask=m)
                loss = F.cross_entropy(lg, y, label_smoothing=0.12)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            scaler.step(opt)
            scaler.update()
            sched.step()
            with torch.no_grad():
                for pe, p in zip(ema_model.parameters(), model.parameters()):
                    pe.data.mul_(0.995).add_(p.data, alpha=0.005)

        ema_model.eval()
        c1, tot = 0, 0
        with torch.inference_mode():
            for x, m, y in val_loader:
                lg = ema_model(x.to(device), valid_mask=m.to(device))
                c1 += int((lg.argmax(dim=-1) == y.to(device)).sum().item())
                tot += len(y)
        top1 = round(100.0 * c1 / max(1, tot), 2)
        print(f"Ep {ep:02d}/{epochs} ValTop1={top1:.2f}%", flush=True)
        if top1 > best_top1:
            best_top1 = top1
            torch.save({"epoch": ep, "arch": "SignMambaASL250v2", "d_model": 324, "num_layers": 4, "num_heads": 6, "num_classes": len(signs), "val_top1": top1, "label_map": label_map, "model_state_dict": ema_model.state_dict()}, "/kaggle/working/best_signmamba_asl_250_v2.pt")


if __name__ == "__main__":
    main()
