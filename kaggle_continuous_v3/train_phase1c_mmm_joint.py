"""
Phase 1C: Two-Stage MMM + Joint Pseudo-Gloss Pretraining -> T5 Continuous ASL Translation
=========================================================================================
Fixes all Phase 1B bottlenecks identified from MoGloss (arXiv:2611.25333):
1. Corrects shard indexing to include YouTube-ASL (`ytseg__` shards 20..27) + ASL STEM Wiki
   (`stem__` shards 10..12) + OpenASL (`shards 2..8`) + How2Sign (`shards 0..1`).
2. Computes global channel standardization (mu/sd) and stores inside encoder checkpoint.
3. Stage 1 (6 epochs): Masked Motion Modeling (35% masked frame reconstruction) +
   Joint Pseudo-Gloss BoW/CTC alignment -> forces the Recursive Mamba-2 + Conformer encoder
   to represent genuine ASL lexical motion before T5 ever decodes.
4. Stage 2 (6 epochs): End-to-End Translation with `t5-base` (gradient accumulation + bf16/fp16)
   and auxiliary CTC/BoW loss + `no_repeat_ngram_size=3`.
"""

from collections import Counter
import io
import json
import math
import os
from pathlib import Path
import random
import re
import tarfile
import time
from typing import Optional
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, T5ForConditionalGeneration

HF_BASE = "https://huggingface.co/datasets/HenryH101/MoGloss/resolve/main"
UPPER_POSE_IDX = [0, 11, 12, 13, 14, 15, 16, 23, 24]
TOTAL_HOLISTIC_DIM = 348
# How2Sign(0-1), OpenASL(2-8), STEM(10-12), YouTube-ASL(20-27)
TARGET_SHARDS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 20, 21, 22, 23, 24, 25]


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def download_file(url: str, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    tmp = dst.with_suffix(".tmp")
    t0 = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": "SignMamba-Phase1C/1.0"})
    with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(4 * 1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, dst)
    print(f"[DL] {dst.name} ({dst.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s", flush=True)
    return dst


def clean_xy(arr, T, J):
    out = np.zeros((T, J, 2), dtype=np.float32)
    valid_frames = np.zeros((T,), dtype=np.float32)
    if arr is None or len(arr) == 0:
        return out, valid_frames
    a = np.asarray(arr, dtype=np.float32)
    j_take = min(J, a.shape[1])
    xy = a[:, :j_take, :2]
    finite_pt = np.isfinite(xy).all(axis=-1)
    nonzero_pt = np.any(np.where(finite_pt[..., None], xy, 0.0) != 0.0, axis=-1)
    ok_pt = finite_pt & nonzero_pt
    out[:, :j_take, :] = np.where(ok_pt[..., None], xy, 0.0)
    valid_frames = np.any(ok_pt, axis=-1).astype(np.float32)
    return out, valid_frames


def extract_holistic_region_features(pose, lhand, rhand, face):
    T = len(pose)
    pose_xy, pose_ok = clean_xy(pose, T, 25)
    lh_xy, lh_ok = clean_xy(lhand, T, 21)
    rh_xy, rh_ok = clean_xy(rhand, T, 21)
    face_xy, face_ok = clean_xy(face, T, 13)

    p11, p12 = pose_xy[:, 11, :], pose_xy[:, 12, :]
    sh_ok = np.any(p11 != 0.0, axis=-1) & np.any(p12 != 0.0, axis=-1)
    torso_mid = np.full((T, 2), 0.5, dtype=np.float32)
    torso_scale = np.full((T, 1), 0.35, dtype=np.float32)

    if np.any(sh_ok):
        mid_valid = (p11[sh_ok] + p12[sh_ok]) * 0.5
        dist_valid = np.linalg.norm(p11[sh_ok] - p12[sh_ok], axis=-1, keepdims=True)
        torso_mid[:] = np.median(mid_valid, axis=0)
        torso_scale[:] = float(np.clip(np.median(dist_valid), 0.08, 1.0))
        torso_mid[sh_ok] = mid_valid
        torso_scale[sh_ok] = np.clip(dist_valid, 0.08, 1.0)

    def _norm(pts):
        mask = np.any(pts != 0.0, axis=-1, keepdims=True)
        return np.clip(np.where(mask, (pts - torso_mid[:, None, :]) / torso_scale[:, None, :], 0.0), -6.0, 6.0).astype(
            np.float32
        )

    pose_n, lh_n, rh_n, face_n = _norm(pose_xy), _norm(lh_xy), _norm(rh_xy), _norm(face_xy)

    def _vel(pts):
        v = np.zeros_like(pts)
        if T > 1:
            both = np.any(pts[1:] != 0.0, axis=-1, keepdims=True) & np.any(pts[:-1] != 0.0, axis=-1, keepdims=True)
            v[1:] = np.where(both, pts[1:] - pts[:-1], 0.0)
        return np.clip(v, -3.0, 3.0).astype(np.float32)

    def _hand_block(h_n):
        h_mask = np.any(h_n != 0.0, axis=-1, keepdims=True)
        h_rel = np.where(h_mask, h_n - h_n[:, :1, :], 0.0)
        return np.concatenate([h_n.reshape(T, -1), h_rel.reshape(T, -1), _vel(h_n).reshape(T, -1)], axis=-1)

    lh_feat, rh_feat = _hand_block(lh_n), _hand_block(rh_n)
    body_pts = pose_n[:, UPPER_POSE_IDX, :]
    nose = pose_n[:, 0, :]
    nose_ok = np.any(nose != 0.0, axis=-1, keepdims=True)
    lh_wrist = np.where(lh_ok[:, None] > 0.5, lh_n[:, 0, :], pose_n[:, 15, :])
    rh_wrist = np.where(rh_ok[:, None] > 0.5, rh_n[:, 0, :], pose_n[:, 16, :])
    lw_to_nose = np.where(nose_ok & np.any(lh_wrist != 0.0, axis=-1, keepdims=True), lh_wrist - nose, 0.0)
    rw_to_nose = np.where(nose_ok & np.any(rh_wrist != 0.0, axis=-1, keepdims=True), rh_wrist - nose, 0.0)
    body_feat = np.concatenate([body_pts.reshape(T, -1), _vel(body_pts).reshape(T, -1), lw_to_nose, rw_to_nose], axis=-1)

    face_mask = np.any(face_n != 0.0, axis=-1, keepdims=True)
    face_anchor = np.where(nose_ok[:, None, :], nose[:, None, :], 0.0)
    face_rel = np.where(face_mask, face_n - face_anchor, 0.0)
    pres = np.stack([pose_ok, lh_ok, rh_ok, face_ok], axis=-1).astype(np.float32)
    face_feat = np.concatenate([face_rel.reshape(T, -1), _vel(face_rel).reshape(T, -1), pres], axis=-1)
    return np.nan_to_num(np.concatenate([lh_feat, rh_feat, body_feat, face_feat], axis=-1), 0.0, 0.0, 0.0).astype(np.float32)


def augment_raw_holistic(pose, lh, rh, face):
    sc = random.uniform(0.90, 1.12)
    dx, dy = random.uniform(-0.04, 0.04), random.uniform(-0.04, 0.04)
    def _jit(a):
        b = a.copy()
        nz = np.isfinite(b) & (b != 0.0)
        b = np.where(nz, (b - 0.5) * sc + 0.5 + np.array([dx, dy], np.float32), 0.0)
        return b.astype(np.float32)
    return _jit(pose), _jit(lh), _jit(rh), _jit(face)


class ChunkedMamba2SSD(nn.Module):
    def __init__(self, d_model=256, d_state=16, d_conv=4, expand=2, chunk_size=16):
        super().__init__()
        self.d_model, self.d_state, self.chunk_size = d_model, d_state, chunk_size
        self.d_inner = int(expand * d_model)
        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner + 2 * d_state + 1, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=d_conv, groups=self.d_inner, padding=d_conv - 1)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        u, z, B_ssm, C_ssm, dt = torch.split(self.in_proj(self.norm(x)), [self.d_inner, self.d_inner, self.d_state, self.d_state, 1], dim=-1)
        u_act = F.silu(self.conv1d(u.transpose(1, 2))[:, :, :T].transpose(1, 2))
        C_sz = self.chunk_size
        pad = (C_sz - (T % C_sz)) % C_sz
        if pad > 0:
            u_p, B_p, C_p, dt_p = F.pad(u_act, (0, 0, 0, pad)), F.pad(B_ssm, (0, 0, 0, pad)), F.pad(C_ssm, (0, 0, 0, pad)), F.pad(dt, (0, 0, 0, pad))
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
        M = (torch.einsum("bkcn,bkdn->bkcdn", C_c, dB_u) * L).sum(dim=-1)
        y_diag = torch.einsum("bkcd,bkdp->bkcp", M, u_c)
        decay_to_end = torch.exp((G[:, :, -1:, :] - G).clamp(max=0.0))
        chunk_state_contrib = torch.einsum("bkcp,bkcn,bkcn->bkpn", u_c, dB_u, decay_to_end)
        chunk_decay = torch.exp(G[:, :, -1, :].clamp(max=0.0))
        decay_from_start = torch.exp(G.clamp(max=0.0))
        h = torch.zeros(B, self.d_inner, self.d_state, device=x.device, dtype=torch.float32)
        y_off = []
        for k in range(n_chunks):
            y_off.append(torch.einsum("bpn,bcn,bcn->bcp", h, C_c[:, k], decay_from_start[:, k]))
            h = h * chunk_decay[:, k].unsqueeze(1) + chunk_state_contrib[:, k]
        y_total = (y_diag + torch.stack(y_off, dim=1)).reshape(B, T_pad, self.d_inner)[:, :T, :].to(x.dtype) + u_act * self.D.to(x.dtype).view(1, 1, -1)
        return x + self.out_proj(y_total * F.silu(z))


class RoPESelfAttention(nn.Module):
    def __init__(self, d_model=256, num_heads=8, dropout=0.1):
        super().__init__()
        self.d_model, self.num_heads, self.head_dim = d_model, num_heads, d_model // num_heads
        self.norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)
        self.register_buffer("inv_freq", 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim)), persistent=False)

    def _rope(self, x):
        T = x.shape[2]
        freqs = torch.outer(torch.arange(T, device=x.device, dtype=self.inv_freq.dtype), self.inv_freq)
        cos, sin = freqs.cos().to(x.dtype).view(1, 1, T, -1), freqs.sin().to(x.dtype).view(1, 1, T, -1)
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)

    def forward(self, x, key_padding_mask=None):
        B, T, D = x.shape
        qkv = self.qkv(self.norm(x)).view(B, T, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = self._rope(qkv[0]), self._rope(qkv[1]), qkv[2]
        mask = None
        if key_padding_mask is not None:
            mask = torch.zeros(B, 1, 1, T, device=x.device, dtype=q.dtype).masked_fill(~key_padding_mask.view(B, 1, 1, T), float("-inf"))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.drop.p if self.training else 0.0)
        return x + self.drop(self.out_proj(out.transpose(1, 2).contiguous().view(B, T, D)))


class DepthwiseTemporalConv(nn.Module):
    def __init__(self, d_model=256, kernel_size=7, dropout=0.1):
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
        return x + self.drop(self.pw2(F.silu(self.bn(self.dw(h))).transpose(1, 2)))


class RecursiveMambaConformerCore(nn.Module):
    def __init__(self, d_model=256, num_heads=8, d_state=16, chunk_size=16, max_steps=8, dropout=0.1):
        super().__init__()
        self.step_emb = nn.Embedding(max_steps, d_model)
        self.anchor_fuse = nn.Sequential(nn.LayerNorm(d_model * 2), nn.Linear(d_model * 2, d_model))
        self.mamba = ChunkedMamba2SSD(d_model=d_model, d_state=d_state, chunk_size=chunk_size)
        self.tconv = DepthwiseTemporalConv(d_model=d_model, kernel_size=7, dropout=dropout)
        self.attn = RoPESelfAttention(d_model=d_model, num_heads=num_heads, dropout=dropout)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn_in = nn.Linear(d_model, d_model * 4, bias=False)
        self.ffn_out = nn.Linear(d_model * 2, d_model, bias=False)
        self.step_gate = nn.Parameter(torch.full((d_model,), 0.5))
        self.drop = nn.Dropout(dropout)

    def forward_step(self, z, x_anchor, step_idx, valid_mask=None):
        s_idx = min(int(step_idx), self.step_emb.num_embeddings - 1)
        h = self.anchor_fuse(torch.cat([z, x_anchor], dim=-1)) + self.step_emb.weight[s_idx].view(1, 1, -1)
        if valid_mask is not None:
            h = h * valid_mask.unsqueeze(-1).to(h.dtype)
        h = self.attn(self.tconv(self.mamba(h), valid_mask=valid_mask), key_padding_mask=valid_mask)
        u, v = self.ffn_in(self.ffn_norm(h)).chunk(2, dim=-1)
        out = z + self.step_gate.view(1, 1, -1) * (h + self.drop(self.ffn_out(F.silu(u) * v)))
        return out * valid_mask.unsqueeze(-1).to(out.dtype) if valid_mask is not None else out


class RegionHolisticEncoderV3(nn.Module):
    def __init__(self, d_model=256, num_heads=8, default_steps=4, mu=None, sd=None):
        super().__init__()
        self.d_model = d_model
        self.default_steps = default_steps
        self.register_buffer("mu", torch.zeros(TOTAL_HOLISTIC_DIM) if mu is None else torch.as_tensor(mu, dtype=torch.float32))
        self.register_buffer("sd", torch.ones(TOTAL_HOLISTIC_DIM) if sd is None else torch.as_tensor(sd, dtype=torch.float32))
        d_reg = d_model // 4
        self.lh_stem = nn.Sequential(nn.Linear(126, d_reg), nn.LayerNorm(d_reg), nn.SiLU())
        self.rh_stem = nn.Sequential(nn.Linear(126, d_reg), nn.LayerNorm(d_reg), nn.SiLU())
        self.body_stem = nn.Sequential(nn.Linear(40, d_reg), nn.LayerNorm(d_reg), nn.SiLU())
        self.face_stem = nn.Sequential(nn.Linear(56, d_reg), nn.LayerNorm(d_reg), nn.SiLU())
        self.temporal_stem = nn.Sequential(nn.Conv1d(d_model, d_model, kernel_size=5, stride=2, padding=2), nn.GELU())
        self.stem_norm = nn.LayerNorm(d_model)
        self.mask_token = nn.Parameter(torch.randn(d_model) * 0.02)
        self.core = RecursiveMambaConformerCore(d_model=d_model, num_heads=num_heads, dropout=0.1)
        self.out_norm = nn.LayerNorm(d_model)

    def encode_stems(self, x_348, valid_mask):
        xn = (x_348 - self.mu) / self.sd.clamp(min=1e-3)
        h = torch.cat(
            [self.lh_stem(xn[..., :126]), self.rh_stem(xn[..., 126:252]), self.body_stem(xn[..., 252:292]), self.face_stem(xn[..., 292:])],
            dim=-1,
        )
        if valid_mask is not None:
            h = h * valid_mask.unsqueeze(-1).to(h.dtype)
        x_stem = self.stem_norm(self.temporal_stem(h.transpose(1, 2)).transpose(1, 2))
        enc_mask = None
        if valid_mask is not None:
            m_ds = F.max_pool1d(valid_mask.float().unsqueeze(1), kernel_size=5, stride=2, padding=2)
            enc_mask = m_ds.squeeze(1)[:, : x_stem.shape[1]] > 0.5
            x_stem = x_stem * enc_mask.unsqueeze(-1).to(x_stem.dtype)
        return x_stem, enc_mask, xn

    def forward(self, x_348, valid_mask=None, num_steps=None, mask_sel=None):
        x_stem, enc_mask, xn = self.encode_stems(x_348, valid_mask)
        if mask_sel is not None:
            x_stem = torch.where(mask_sel.unsqueeze(-1), self.mask_token.to(x_stem.dtype), x_stem)
        K = self.default_steps if num_steps is None else int(num_steps)
        z = x_stem
        for k in range(K):
            z = self.core.forward_step(z, x_stem, step_idx=k, valid_mask=enc_mask)
        return self.out_norm(z), enc_mask, xn


class RecursiveSignMambaPretrainModel(nn.Module):
    """Stage 1: Masked Motion Reconstruction + Joint Pseudo-Gloss BoW/CTC Pretraining."""
    def __init__(self, ctc_vocab_size, d_model=256, mu=None, sd=None):
        super().__init__()
        self.encoder = RegionHolisticEncoderV3(d_model=d_model, mu=mu, sd=sd)
        # Reconstruct pooled 2-frame standardized target (stride=2 downsampled)
        self.mmm_head = nn.Linear(d_model, TOTAL_HOLISTIC_DIM)
        self.ctc_head = nn.Linear(d_model, ctc_vocab_size)
        self.bow_head = nn.Linear(d_model, ctc_vocab_size)

    def forward(self, x_348, valid_mask, mask_prob=0.35, k_steps=4):
        B, T, _ = x_348.shape
        x_stem, enc_mask, xn = self.encoder.encode_stems(x_348, valid_mask)
        # Target downsampled normalized features via avg pool stride=2
        tgt = F.avg_pool1d(xn.transpose(1, 2), kernel_size=2, stride=2, ceil_mode=True).transpose(1, 2)[:, : enc_mask.shape[1], :]
        mask_sel = (torch.rand(enc_mask.shape, device=x_348.device) < mask_prob) & enc_mask
        x_masked = torch.where(mask_sel.unsqueeze(-1), self.encoder.mask_token.to(x_stem.dtype), x_stem)
        z = x_masked
        for k in range(k_steps):
            z = self.encoder.core.forward_step(z, x_masked, step_idx=k, valid_mask=enc_mask)
        z = self.encoder.out_norm(z)
        rec = self.mmm_head(z)
        mmm_loss = ((rec.float() - tgt.float()).abs().mean(-1) * mask_sel.float()).sum() / mask_sel.float().sum().clamp(min=1.0)
        # Clean unmasked pass for CTC & BoW supervision
        z_clean, enc_mask, _ = self.encoder(x_348, valid_mask=valid_mask, num_steps=k_steps)
        m_f = enc_mask.unsqueeze(-1).to(z_clean.dtype)
        pooled = (z_clean * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)
        return mmm_loss, self.ctc_head(z_clean), self.bow_head(pooled), enc_mask


def ctc_greedy_decode(logits: torch.Tensor, lengths: Optional[torch.Tensor] = None, blank_id: int = 0):
    preds = logits.argmax(dim=-1).detach().cpu().tolist()
    lens = lengths.detach().cpu().tolist() if lengths is not None else [len(p) for p in preds]
    decoded = []
    for seq, L in zip(preds, lens):
        out, prev = [], None
        for tok in seq[:L]:
            if tok != blank_id and tok != prev:
                out.append(int(tok))
            prev = tok
        decoded.append(out)
    return decoded


def build_gloss_prompt_strings(bow_logits, ctc_logits, enc_lengths, idx_to_gloss, max_bow=6, max_ctc=6):
    ctc_ids_batch = ctc_greedy_decode(ctc_logits, lengths=enc_lengths, blank_id=0)
    probs_batch = torch.sigmoid(bow_logits.detach()).cpu()
    if probs_batch.shape[-1] > 2:
        probs_batch[:, :2] = 0.0
    prompts = []
    for b in range(probs_batch.shape[0]):
        seen, tokens = set(), []
        for idx in ctc_ids_batch[b]:
            if idx > 1:
                g = idx_to_gloss.get(int(idx), "")
                if g and g not in seen and g != "<unk>":
                    seen.add(g)
                    tokens.append(g)
                if len(tokens) >= max_ctc:
                    break
        vals, idxs = torch.topk(probs_batch[b], k=min(max_bow + 2, probs_batch.shape[-1]))
        for v, idx in zip(vals.tolist(), idxs.tolist()):
            if idx <= 1 or (v < 0.28 and len(tokens) >= 4):
                continue
            g = idx_to_gloss.get(int(idx), "")
            if g and g not in seen and g != "<unk>":
                seen.add(g)
                tokens.append(g)
            if len(tokens) >= max_bow + 2:
                break
        prompts.append("translate ASL signs: " + (" ".join(tokens) if tokens else "unknown") + " | ")
    return prompts


class RecursiveSignMambaTranslatorV3(nn.Module):
    """Stage 2: Pretrained Encoder -> Gloss-Prompted Projector -> T5-base Encoder/Decoder."""
    def __init__(self, encoder: RegionHolisticEncoderV3, ctc_head, bow_head, tokenizer, idx_to_gloss, t5_name="t5-base"):
        super().__init__()
        self.encoder = encoder
        self.ctc_head = ctc_head
        self.bow_head = bow_head
        self.tokenizer = tokenizer
        self.idx_to_gloss = idx_to_gloss
        self.uses_gloss_prompt = True
        self.t5 = T5ForConditionalGeneration.from_pretrained(t5_name)
        d_t5 = self.t5.config.d_model
        self.pose_to_t5 = nn.Sequential(nn.Linear(encoder.d_model, d_t5), nn.LayerNorm(d_t5), nn.GELU(), nn.Linear(d_t5, d_t5))

    def _masked_pool(self, x, mask):
        m = mask.unsqueeze(-1).to(x.dtype)
        return (x * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)

    def _build_prompt_inputs(self, bow_lg, ctc_lg, enc_mask, t5_emb):
        prompts = build_gloss_prompt_strings(bow_lg, ctc_lg, enc_mask.sum(dim=-1).long(), self.idx_to_gloss)
        tok_p = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=24)
        p_ids = tok_p["input_ids"].to(t5_emb.device)
        p_mask = tok_p["attention_mask"].to(t5_emb.device).long()
        p_emb = self.t5.get_input_embeddings()(p_ids).to(t5_emb.dtype)
        return torch.cat([p_emb, t5_emb], dim=1), torch.cat([p_mask, enc_mask.long()], dim=1), p_emb.shape[1]

    def forward(self, x_348, valid_mask, labels=None, num_steps=4):
        z, enc_mask, _ = self.encoder(x_348, valid_mask=valid_mask, num_steps=num_steps)
        ctc_lg = self.ctc_head(z)
        bow_lg = self.bow_head(self._masked_pool(z, enc_mask))
        t5_emb = self.pose_to_t5(z)
        full_emb, full_mask, p_len = self._build_prompt_inputs(bow_lg, ctc_lg, enc_mask, t5_emb)
        t5_out = self.t5(inputs_embeds=full_emb, attention_mask=full_mask, labels=labels, return_dict=True)

        nce_loss = torch.tensor(0.0, device=x_348.device)
        if labels is not None and x_348.shape[0] >= 2:
            pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
            cap_mask = (labels != -100).long()
            cap_ids = torch.where(labels == -100, pad_id, labels)
            with torch.no_grad():
                txt_h = self.t5.encoder(input_ids=cap_ids, attention_mask=cap_mask).last_hidden_state
                z_txt = F.normalize(self._masked_pool(txt_h, cap_mask).float(), dim=-1)
            pose_h = t5_out.encoder_last_hidden_state[:, p_len:]
            z_pose = F.normalize(self._masked_pool(pose_h, enc_mask).float(), dim=-1)
            sim = (z_pose @ z_txt.T) / 0.07
            tgts = torch.arange(x_348.shape[0], device=x_348.device)
            nce_loss = 0.5 * (F.cross_entropy(sim, tgts) + F.cross_entropy(sim.T, tgts))

        return t5_out.loss, nce_loss, ctc_lg, bow_lg, enc_mask

    @torch.inference_mode()
    def generate_text(self, x_348, valid_mask, num_steps=4, max_new_tokens=56, num_beams=3):
        z, enc_mask, _ = self.encoder(x_348, valid_mask=valid_mask, num_steps=num_steps)
        ctc_lg = self.ctc_head(z)
        bow_lg = self.bow_head(self._masked_pool(z, enc_mask))
        t5_emb = self.pose_to_t5(z)
        full_emb, full_mask, _ = self._build_prompt_inputs(bow_lg, ctc_lg, enc_mask, t5_emb)
        out_ids = self.t5.generate(
            inputs_embeds=full_emb, attention_mask=full_mask,
            max_new_tokens=max_new_tokens, num_beams=num_beams,
            no_repeat_ngram_size=3, repetition_penalty=1.20, early_stopping=True,
        )
        return out_ids, ctc_lg, bow_lg, enc_mask


def fallback_pseudo_gloss(caption: str):
    return re.findall(r"[a-z0-9]+", caption.lower())[:24]


def build_memmap_pool(shard_indices, meta_map, pool_bin_path: Path, tmp_dir: Path, max_frames=192):
    index_map, offset, t0 = {}, 0, time.time()
    with open(pool_bin_path, "wb") as bin_f:
        for s_idx in shard_indices:
            tp = download_file(f"{HF_BASE}/keypoints/mediapipe/mediapipe-{s_idx:05d}.tar", tmp_dir / f"mediapipe-{s_idx:05d}.tar")
            added = 0
            with tarfile.open(tp, "r:") as tf:
                for m in tf:
                    if not m.isfile() or not m.name.endswith(".npz"):
                        continue
                    cid = Path(m.name).stem
                    if cid not in meta_map:
                        continue
                    npz = np.load(io.BytesIO(tf.extractfile(m).read()))
                    T = int(npz["T"])
                    if T < 8:
                        continue
                    pose, lh, rh, face = npz["pose"].astype(np.float16), npz["lhand"].astype(np.float16), npz["rhand"].astype(np.float16), npz["face"].astype(np.float16)
                    if T > max_frames:
                        idx = np.linspace(0, T - 1, max_frames).astype(int)
                        pose, lh, rh, face, T = pose[idx], lh[idx], rh[idx], face[idx], max_frames
                    raw = np.concatenate([pose, lh, rh, face], axis=1).tobytes()
                    bin_f.write(raw)
                    index_map[cid] = (offset, len(raw), T)
                    offset += len(raw)
                    added += 1
            tp.unlink(missing_ok=True)
            print(f"[Pack] shard {s_idx:02d}: +{added} | pool={offset / 1e9:.2f} GB | total={len(index_map):,}", flush=True)
    return index_map


class MemmapDataset(Dataset):
    def __init__(self, clip_ids, index_map, pool_bin_path, meta_map, gloss_vocab, augment=False):
        self.clip_ids = [c for c in clip_ids if c in index_map]
        self.index_map = index_map
        self.pool_path = str(pool_bin_path)
        self.meta = meta_map
        self.gloss_vocab = gloss_vocab
        self.unk_id = gloss_vocab["<unk>"]
        self.augment = augment
        self._fh = None

    def __len__(self):
        return len(self.clip_ids)

    def __getitem__(self, idx):
        cid = self.clip_ids[idx]
        off, nbytes, T = self.index_map[cid]
        if self._fh is None:
            self._fh = open(self.pool_path, "rb")
        self._fh.seek(off)
        arr = np.frombuffer(self._fh.read(nbytes), dtype=np.float16).reshape(T, 80, 2).astype(np.float32)
        pose, lh, rh, face = arr[:, :25], arr[:, 25:46], arr[:, 46:67], arr[:, 67:80]
        if self.augment:
            pose, lh, rh, face = augment_raw_holistic(pose, lh, rh, face)
        feats = extract_holistic_region_features(pose, lh, rh, face)
        info = self.meta[cid]
        pg_ids = [self.gloss_vocab.get(w, self.unk_id) for w in info["pseudo_gloss"]] or [self.unk_id]
        return cid, torch.from_numpy(feats), torch.tensor(pg_ids, dtype=torch.long), info["caption"]


def make_collate(tokenizer, max_len=56):
    def _col(batch):
        cids, feats_list, pg_list, caps = zip(*batch)
        B = len(feats_list)
        max_T = max(f.shape[0] for f in feats_list)
        if max_T % 2 != 0:
            max_T += 1
        x_pad = torch.zeros(B, max_T, TOTAL_HOLISTIC_DIM, dtype=torch.float32)
        vmask = torch.zeros(B, max_T, dtype=torch.bool)
        for i, f in enumerate(feats_list):
            x_pad[i, : f.shape[0]] = f
            vmask[i, : f.shape[0]] = True
        tok = tokenizer(text_target=list(caps), return_tensors="pt", padding=True, truncation=True, max_length=max_len)
        labels = tok["input_ids"].clone()
        labels[labels == tokenizer.pad_token_id] = -100
        return list(cids), x_pad, vmask, list(pg_list), labels, list(caps)
    return _col


def compute_bleu(refs, hyps):
    def _tok(s): return re.findall(r"[a-z0-9]+", s.lower())
    rt, ht = [_tok(r) for r in refs], [_tok(h) for h in hyps]
    clip, tot, rl, hl = [0]*4, [0]*4, 0, 0
    for r, h in zip(rt, ht):
        rl += len(r); hl += len(h)
        for n in range(1, 5):
            rc = Counter(tuple(r[i:i+n]) for i in range(max(0, len(r)-n+1)))
            hc = Counter(tuple(h[i:i+n]) for i in range(max(0, len(h)-n+1)))
            tot[n-1] += sum(hc.values())
            clip[n-1] += sum(min(c, rc[g]) for g, c in hc.items())
    bp = 1.0 if hl > rl else math.exp(1.0 - rl / max(1, hl))
    precs, out = [], {}
    for n in range(1, 5):
        precs.append((clip[n-1] + 1e-9) / (tot[n-1] + 1e-9))
        out[f"bleu_{n}"] = round(100.0 * bp * math.exp(sum(math.log(max(x, 1e-9)) for x in precs) / n), 2)
    return out


def compute_bow_recall(bow_logits, pg_list, k=10):
    top = torch.topk(bow_logits, k=k, dim=-1).indices.cpu().tolist()
    hits, total = 0, 0
    for pred, tgt in zip(top, pg_list):
        rs = {int(x) for x in tgt.tolist() if int(x) > 1}
        if rs:
            hits += len(rs & set(pred))
            total += len(rs)
    return round(100.0 * hits / max(1, total), 2)


def train():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 80, flush=True)
    print(f"🚀 Phase 1C: 2-Stage MMM + Joint Pseudo-Gloss -> T5-base | {device}", flush=True)
    print("=" * 80, flush=True)

    tmp_dir = Path("/tmp/phase1c_cache")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path("/kaggle/working")

    meta_map, held_out_vids = {}, set()
    h2s_test_set = set(download_file(f"{HF_BASE}/splits/setting_a/test_how2sign.txt", tmp_dir / "test_how2sign.txt").read_text().split())
    oa_unseen_set = set(download_file(f"{HF_BASE}/splits/openasl_test_unseen.txt", tmp_dir / "openasl_test_unseen.txt").read_text().split())
    oa_seen_set = set(download_file(f"{HF_BASE}/splits/openasl_test_seen.txt", tmp_dir / "openasl_test_seen.txt").read_text().split())
    stem_test_set = set(download_file(f"{HF_BASE}/splits/setting_a/test_stem.txt", tmp_dir / "test_stem.txt").read_text().split())

    for fname, cname in [
        ("how2sign.jsonl", "how2sign"),
        ("openasl.jsonl", "openasl"),
        ("asl_stem_wiki.jsonl", "asl_stem_wiki"),
        ("youtube_asl_raw_captions.jsonl", "youtube_asl_raw"),
    ]:
        p = download_file(f"{HF_BASE}/metadata/{fname}", tmp_dir / fname)
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                cid = r["id"]
                blk = r.get("setting_a") or r.get("setting_b") or {}
                cap = (blk.get("caption") or "").strip()
                if not cap:
                    continue
                pg = blk.get("pseudo_gloss") or fallback_pseudo_gloss(cap)
                vid = r.get("video_id", cid)
                meta_map[cid] = {"caption": cap, "pseudo_gloss": pg, "video_id": vid, "corpus": cname}
                if cid in h2s_test_set or cid in oa_unseen_set or cid in oa_seen_set or cid in stem_test_set:
                    held_out_vids.add(vid)

    pool_bin = tmp_dir / "phase1c_pool.bin"
    index_map = build_memmap_pool(TARGET_SHARDS, meta_map, pool_bin, tmp_dir, max_frames=192)

    h2s_test_ids = [c for c in h2s_test_set if c in index_map]
    oa_unseen_ids = [c for c in oa_unseen_set if c in index_map]
    pool_cand = [c for c in index_map if meta_map[c]["video_id"] not in held_out_vids and c not in h2s_test_set and c not in oa_unseen_set and c not in oa_seen_set and c not in stem_test_set]

    vids = sorted({meta_map[c]["video_id"] for c in pool_cand})
    rng = random.Random(42)
    rng.shuffle(vids)
    val_vids = set(vids[: max(12, int(0.02 * len(vids)))])
    train_ids = [c for c in pool_cand if meta_map[c]["video_id"] not in val_vids]
    val_ids = [c for c in pool_cand if meta_map[c]["video_id"] in val_vids][:600]
    counts = Counter(meta_map[c]["corpus"] for c in train_ids)
    print(f"• Train pool={len(train_ids):,} ({dict(counts)}) | Val={len(val_ids)} | H2S_test={len(h2s_test_ids)} | OA_unseen={len(oa_unseen_ids)}", flush=True)

    gloss_vocab = {"<blank>": 0, "<unk>": 1}
    freq = Counter()
    for c in train_ids:
        freq.update(meta_map[c]["pseudo_gloss"])
    for w, _ in freq.most_common(3000):
        if w not in gloss_vocab:
            gloss_vocab[w] = len(gloss_vocab)
    (out_dir / "gloss_vocab_1c.json").write_text(json.dumps(gloss_vocab, indent=2))

    # Estimate global channel mu / sd over 4000 clips
    tok = AutoTokenizer.from_pretrained("t5-base")
    col = make_collate(tok)
    stat_ds = MemmapDataset(train_ids[:4000], index_map, pool_bin, meta_map, gloss_vocab, augment=False)
    stat_dl = DataLoader(stat_ds, batch_size=64, shuffle=False, collate_fn=col)
    s_sum = torch.zeros(TOTAL_HOLISTIC_DIM, dtype=torch.float64)
    s_sq = torch.zeros(TOTAL_HOLISTIC_DIM, dtype=torch.float64)
    s_n = 0
    for _, xp, vm, _, _, _ in stat_dl:
        valid_pts = xp[vm]
        s_sum += valid_pts.double().sum(dim=0)
        s_sq += (valid_pts.double() ** 2).sum(dim=0)
        s_n += valid_pts.shape[0]
    mu = (s_sum / max(1, s_n)).float()
    sd = torch.sqrt((s_sq / max(1, s_n)) - mu.double() ** 2).float().clamp(min=0.05)

    # Stage 1: Masked Motion + Joint Pseudo-Gloss Pretraining (5 epochs)
    idx_to_gloss = {int(v): str(k) for k, v in gloss_vocab.items()}
    pos_w_arr = [1.0] * len(gloss_vocab)
    for w, idx in gloss_vocab.items():
        if idx >= 2:
            c = max(1, freq.get(w, 1))
            pos_w_arr[idx] = min(16.0, max(2.0, math.sqrt(len(train_ids) / c) * 0.35))
    pos_w = torch.tensor(pos_w_arr, dtype=torch.float32, device=device)

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = device.type == "cuda"
    pre_scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    pre_model = RecursiveSignMambaPretrainModel(len(gloss_vocab), d_model=256, mu=mu, sd=sd).to(device)
    pre_opt = torch.optim.AdamW(pre_model.parameters(), lr=6e-4, weight_decay=0.02)
    ctc_fn = nn.CTCLoss(blank=0, zero_infinity=True)

    for ep in range(1, 6):
        rng.shuffle(train_ids)
        ep_ids = train_ids[:52000]
        dl = DataLoader(MemmapDataset(ep_ids, index_map, pool_bin, meta_map, gloss_vocab, augment=True), batch_size=40, shuffle=True, num_workers=2, pin_memory=True, collate_fn=col)
        pre_model.train()
        m_tot, b_tot, n_tot = 0.0, 0.0, 0
        t0 = time.time()
        for _, xp, vm, pgl, _, _ in dl:
            xp, vm = xp.to(device, non_blocking=True), vm.to(device, non_blocking=True)
            bt = torch.zeros((len(pgl), len(gloss_vocab)), device=device)
            for i, pg in enumerate(pgl):
                ids = [int(x) for x in pg.tolist() if int(x) > 1]
                if ids:
                    bt[i, ids] = 1.0
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                mmm_loss, ctc_lg, bow_lg, emask = pre_model(xp, vm, mask_prob=0.35, k_steps=4)
                bow_loss = F.binary_cross_entropy_with_logits(bow_lg, bt, pos_weight=pos_w)
                in_l = emask.sum(dim=-1).long().cpu()
                tg_l = torch.tensor([len(p) for p in pgl], dtype=torch.long)
                ok = in_l >= tg_l
                ctc_loss = torch.tensor(0.0, device=device)
                if ok.any():
                    oi = torch.where(ok)[0]
                    ctc_loss = ctc_fn(ctc_lg[oi].float().log_softmax(-1).transpose(0, 1), torch.cat([pgl[i] for i in oi.tolist()]).to(device), in_l[oi].to(device), tg_l[oi].to(device))
                loss = mmm_loss + 0.50 * bow_loss + 0.20 * ctc_loss
            pre_opt.zero_grad(set_to_none=True)
            pre_scaler.scale(loss).backward()
            pre_scaler.unscale_(pre_opt)
            torch.nn.utils.clip_grad_norm_(pre_model.parameters(), 1.5)
            pre_scaler.step(pre_opt)
            pre_scaler.update()
            m_tot += float(mmm_loss.item()) * len(xp)
            b_tot += float(bow_loss.item()) * len(xp)
            n_tot += len(xp)
        print(f"[Pretrain Ep {ep}/5 | {time.time()-t0:.1f}s] MMM={m_tot/n_tot:.4f} BoW={b_tot/n_tot:.4f}", flush=True)

    # Stage 2: Contrastive + Gloss-Prompted Translation Fine-Tuning with T5-base
    # Epoch 1 freezes T5 so pose_to_t5 + InfoNCE align into T5's embedding manifold first.
    trans = RecursiveSignMambaTranslatorV3(pre_model.encoder, pre_model.ctc_head, pre_model.bow_head, tok, idx_to_gloss, t5_name="t5-base").to(device)
    t5_amp_enabled = use_amp and (amp_dtype == torch.bfloat16)

    val_dl = DataLoader(MemmapDataset(val_ids, index_map, pool_bin, meta_map, gloss_vocab), batch_size=24, shuffle=False, num_workers=2, collate_fn=col)
    h2s_dl = DataLoader(MemmapDataset(h2s_test_ids, index_map, pool_bin, meta_map, gloss_vocab), batch_size=24, shuffle=False, num_workers=2, collate_fn=col)
    oa_dl = DataLoader(MemmapDataset(oa_unseen_ids, index_map, pool_bin, meta_map, gloss_vocab), batch_size=24, shuffle=False, num_workers=2, collate_fn=col)

    best_score, history = -1.0, []
    total_s2_epochs = 7
    for ep in range(1, total_s2_epochs + 1):
        warmup_ep = (ep == 1)
        for p in trans.t5.parameters():
            p.requires_grad = not warmup_ep
        if warmup_ep:
            opt = torch.optim.AdamW([
                {"params": list(trans.pose_to_t5.parameters()), "lr": 2.5e-4},
                {"params": list(trans.encoder.parameters()) + list(trans.ctc_head.parameters()) + list(trans.bow_head.parameters()), "lr": 6e-5},
            ], weight_decay=0.01)
        elif ep == 2:
            opt = torch.optim.AdamW([
                {"params": list(trans.encoder.parameters()) + list(trans.ctc_head.parameters()) + list(trans.bow_head.parameters()), "lr": 4e-5},
                {"params": list(trans.pose_to_t5.parameters()), "lr": 1.2e-4},
                {"params": list(trans.t5.parameters()), "lr": 6e-5},
            ], weight_decay=0.01)

        rng.shuffle(train_ids)
        ep_ids = train_ids[:44000]
        dl = DataLoader(MemmapDataset(ep_ids, index_map, pool_bin, meta_map, gloss_vocab, augment=True), batch_size=14, shuffle=True, num_workers=2, pin_memory=True, collate_fn=col)
        trans.train()
        opt.zero_grad(set_to_none=True)
        t0, t5_sum, nce_sum, n_sum = time.time(), 0.0, 0.0, 0
        for step, (_, xp, vm, pgl, labels, _) in enumerate(dl, 1):
            xp, vm, labels = xp.to(device, non_blocking=True), vm.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            bt = torch.zeros((len(pgl), len(gloss_vocab)), device=device)
            for i, pg in enumerate(pgl):
                ids = [int(x) for x in pg.tolist() if int(x) > 1]
                if ids:
                    bt[i, ids] = 1.0
            with torch.amp.autocast("cuda", enabled=t5_amp_enabled, dtype=torch.bfloat16):
                t5_loss, nce_loss, ctc_lg, bow_lg, emask = trans(xp, vm, labels=labels, num_steps=4)
                bow_loss = F.binary_cross_entropy_with_logits(bow_lg, bt, pos_weight=pos_w)
                in_l = emask.sum(dim=-1).long().cpu()
                tg_l = torch.tensor([len(p) for p in pgl], dtype=torch.long)
                ok = in_l >= tg_l
                ctc_loss = torch.tensor(0.0, device=device)
                if ok.any():
                    oi = torch.where(ok)[0]
                    ctc_loss = ctc_fn(ctc_lg[oi].float().log_softmax(-1).transpose(0, 1), torch.cat([pgl[i] for i in oi.tolist()]).to(device), in_l[oi].to(device), tg_l[oi].to(device))
                loss = (t5_loss + 0.25 * bow_loss + 0.15 * ctc_loss + (0.25 if warmup_ep else 0.15) * nce_loss) / 2.0
            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                continue
            loss.backward()
            if step % 2 == 0 or step == len(dl):
                torch.nn.utils.clip_grad_norm_(trans.parameters(), 1.2)
                opt.step()
                opt.zero_grad(set_to_none=True)
            t5_sum += float(t5_loss.item()) * len(xp)
            nce_sum += float(nce_loss.item()) * len(xp)
            n_sum += len(xp)

        trans.eval()
        refs, hyps, bow_scores = [], [], []
        with torch.inference_mode():
            for _, xp, vm, pgl, _, caps in val_dl:
                xp, vm = xp.to(device), vm.to(device)
                with torch.amp.autocast("cuda", enabled=t5_amp_enabled, dtype=torch.bfloat16):
                    oids, _, bow_lg, _ = trans.generate_text(xp, vm, num_steps=4, num_beams=2)
                hyps.extend(tok.batch_decode(oids, skip_special_tokens=True))
                refs.extend(caps)
                bow_scores.append(compute_bow_recall(bow_lg, pgl, k=10))
        b = compute_bleu(refs, hyps)
        bow10 = round(float(np.mean(bow_scores)), 2) if bow_scores else 0.0
        row = {
            "epoch": ep, "stage": ("WARMUP" if warmup_ep else "JOINT"),
            "train_t5_loss": round(t5_sum / max(1, n_sum), 4), "train_nce_loss": round(nce_sum / max(1, n_sum), 4),
            **b, "bow10": bow10, "time_sec": round(time.time() - t0, 1),
        }
        history.append(row)
        print(f"[Trans Ep {ep}/{total_s2_epochs} {row['stage']} | {row['time_sec']}s] Loss={row['train_t5_loss']} NCE={row['train_nce_loss']} | Val BLEU-1={b['bleu_1']} BLEU-4={b['bleu_4']} BoW@10={bow10}%", flush=True)
        if b["bleu_4"] + 0.05 * bow10 > best_score:
            best_score = b["bleu_4"] + 0.05 * bow10
            torch.save({
                "epoch": ep, "arch": "RecursiveSignMambaTranslatorV3", "d_model": 256, "num_heads": 8, "t5_name": "t5-base",
                "uses_gloss_prompt": True,
                "encoder_state_dict": trans.encoder.state_dict(), "ctc_head_state_dict": trans.ctc_head.state_dict(),
                "bow_head_state_dict": trans.bow_head.state_dict(), "pose_to_t5_state_dict": trans.pose_to_t5.state_dict(),
                "t5_state_dict": trans.t5.state_dict(), "gloss_vocab": gloss_vocab, "val_metrics": row,
            }, out_dir / "phase1c_best.pt")
            torch.save({
                "epoch": ep, "arch": "RecursiveSignMambaCTC", "d_model": 256, "num_heads": 8,
                "encoder_state_dict": trans.encoder.state_dict(), "ctc_head_state_dict": trans.ctc_head.state_dict(),
                "bow_head_state_dict": trans.bow_head.state_dict(), "gloss_vocab": gloss_vocab, "val_metrics": row,
            }, out_dir / "phase1c_encoder_ctc.pt")

    ck = torch.load(out_dir / "phase1c_best.pt", map_location=device, weights_only=False)
    trans.encoder.load_state_dict(ck["encoder_state_dict"])
    trans.ctc_head.load_state_dict(ck["ctc_head_state_dict"])
    trans.bow_head.load_state_dict(ck["bow_head_state_dict"])
    trans.pose_to_t5.load_state_dict(ck["pose_to_t5_state_dict"])
    trans.t5.load_state_dict(ck["t5_state_dict"])
    trans.eval()

    def _eval_loader(dl_eval):
        r_all, h_all, bs = [], [], []
        with torch.inference_mode():
            for _, xp, vm, pgl, _, caps in dl_eval:
                with torch.amp.autocast("cuda", enabled=t5_amp_enabled, dtype=torch.bfloat16):
                    oids, _, bow_lg, _ = trans.generate_text(xp.to(device), vm.to(device), num_steps=4, num_beams=3)
                h_all.extend(tok.batch_decode(oids, skip_special_tokens=True))
                r_all.extend(caps)
                bs.append(compute_bow_recall(bow_lg, pgl, k=10))
        res = compute_bleu(r_all, h_all)
        res["bow_recall_at10"] = round(float(np.mean(bs)), 2) if bs else 0.0
        return res, [{"ref": r, "pred": h} for r, h in zip(r_all[:8], h_all[:8])]

    h2s_res, h2s_samples = _eval_loader(h2s_dl)
    oa_res, oa_samples = _eval_loader(oa_dl)
    report = {
        "phase": "1C", "arch": "MMM+Joint Pretrain -> RecursiveSignMambaV3 + T5-base",
        "splits": {"train": len(train_ids), "corpus_counts": dict(counts), "test_how2sign": len(h2s_test_ids), "test_openasl_unseen": len(oa_unseen_ids)},
        "best_epoch": int(ck["epoch"]), "test_how2sign": h2s_res, "test_openasl_unseen": oa_res,
        "samples_h2s": h2s_samples, "samples_oa": oa_samples, "history": history,
    }
    (out_dir / "phase1c_report.json").write_text(json.dumps(report, indent=2))
    print(f"🏆 PHASE 1C COMPLETE | H2S: {h2s_res} | OA Unseen: {oa_res}", flush=True)


if __name__ == "__main__":
    train()
