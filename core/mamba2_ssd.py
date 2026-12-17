"""
Shared Mamba-2 State Space Duality (SSD), RoPE Attention, Depthwise Conformer,
and SignMambaASL250 architectures for SignMamba-ASL.
"""

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

HAND_PARENTS = [0, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19]
TIP_IDXS = [4, 8, 12, 16, 20]
MCP_IDXS = [2, 5, 9, 13, 17]
PAIR_A = [0, 0, 0, 0, 1, 1, 1, 2, 2, 3]
PAIR_B = [1, 2, 3, 4, 2, 3, 4, 3, 4, 4]


class ChunkedMamba2SSD(nn.Module):
    """
    Pure-PyTorch Chunked Mamba-2 State Space Duality (SSD) layer.
    Computes exact causal linear recurrence inside chunks via matrix ops and propagates
    chunk boundary states with zero frame-by-frame Python loops.
    """

    def __init__(
        self,
        d_model: int = 192,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        chunk_size: int = 16,
    ):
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
            self.d_inner,
            self.d_inner,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
        )
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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
        diff = (G.unsqueeze(3) - G.unsqueeze(2)).masked_fill(
            ~causal_mask.view(1, 1, C_sz, C_sz, 1), -1e9
        )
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
    def __init__(self, d_model: int = 192, num_heads: int = 6, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        assert self.head_dim % 2 == 0
        self.norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _apply_rope(self, x: torch.Tensor) -> torch.Tensor:
        T = x.shape[2]
        t = torch.arange(T, device=x.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        cos = freqs.cos().to(x.dtype).view(1, 1, T, -1)
        sin = freqs.sin().to(x.dtype).view(1, 1, T, -1)
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv(self.norm(x)).view(B, T, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = self._apply_rope(qkv[0]), self._apply_rope(qkv[1]), qkv[2]
        attn_mask = None
        if key_padding_mask is not None:
            attn_mask = torch.zeros(B, 1, 1, T, device=x.device, dtype=q.dtype)
            attn_mask = attn_mask.masked_fill(~key_padding_mask.view(B, 1, 1, T), float("-inf"))
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.drop.p if self.training else 0.0
        )
        return x + self.drop(self.out_proj(out.transpose(1, 2).contiguous().view(B, T, D)))


class DepthwiseTemporalConv(nn.Module):
    def __init__(self, d_model: int = 192, kernel_size: int = 7, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.pw1 = nn.Linear(d_model, d_model * 2)
        self.dw = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_size, padding=kernel_size // 2, groups=d_model
        )
        self.bn = nn.BatchNorm1d(d_model)
        self.pw2 = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        a, b = self.pw1(self.norm(x)).chunk(2, dim=-1)
        h = (a * torch.sigmoid(b)).transpose(1, 2)
        if valid_mask is not None:
            h = h * valid_mask.unsqueeze(1).to(h.dtype)
        h = F.silu(self.bn(self.dw(h))).transpose(1, 2)
        return x + self.drop(self.pw2(h))


class HybridMambaConformerBlock(nn.Module):
    def __init__(self, d_model: int = 288, num_heads: int = 6, d_state: int = 16, chunk_size: int = 16, dropout: float = 0.20):
        super().__init__()
        self.mamba = ChunkedMamba2SSD(d_model=d_model, d_state=d_state, chunk_size=chunk_size)
        self.tconv = DepthwiseTemporalConv(d_model=d_model, kernel_size=7, dropout=dropout)
        self.attn = RoPESelfAttention(d_model=d_model, num_heads=num_heads, dropout=dropout)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn_in = nn.Linear(d_model, d_model * 4, bias=False)
        self.ffn_out = nn.Linear(d_model * 2, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.mamba(x)
        h = self.tconv(h, valid_mask=valid_mask)
        h = self.attn(h, key_padding_mask=valid_mask)
        u, v = self.ffn_in(self.ffn_norm(h)).chunk(2, dim=-1)
        h = h + self.drop(self.ffn_out(F.silu(u) * v))
        if valid_mask is not None:
            h = h * valid_mask.unsqueeze(-1).to(h.dtype)
        return h


class SignMambaASL250(nn.Module):
    """
    250-Class Isolated ASL Classifier on 66 GISLR landmarks (40 Lips + 21 DomHand + 5 ArmPose).
    Matches kaggle_gislr/train_gislr250.py identically for strict=True checkpoint loading.
    """

    def __init__(
        self,
        num_classes: int = 250,
        d_model: int = 288,
        num_layers: int = 3,
        num_heads: int = 6,
        lips_mean=None,
        lips_std=None,
        hand_mean=None,
        hand_std=None,
        pose_mean=None,
        pose_std=None,
        dropout: float = 0.20,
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

        d_reg = d_model // 3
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

    def _safe_vel(self, seq: torch.Tensor) -> torch.Tensor:
        v = torch.zeros_like(seq)
        present = seq.abs().sum(dim=-1, keepdim=True) > 1e-6
        both = present[:, 1:] & present[:, :-1]
        v[:, 1:] = torch.where(both, seq[:, 1:] - seq[:, :-1], torch.zeros_like(seq[:, 1:]))
        return v.clamp(-4.0, 4.0)

    def extract_embedding(self, x_66_2: torch.Tensor, valid_mask: Optional[torch.Tensor] = None):
        B, T, _, _ = x_66_2.shape
        lips_raw = x_66_2[:, :, :40, :2]
        hand_raw = x_66_2[:, :, 40:61, :2]
        pose_raw = x_66_2[:, :, 61:66, :2]

        lips_ok = lips_raw.abs().sum(dim=(2, 3)) > 1e-6
        hand_ok = hand_raw.abs().sum(dim=(2, 3)) > 1e-6
        pose_ok = pose_raw.abs().sum(dim=(2, 3)) > 1e-6

        lips_m = lips_raw.abs().sum(dim=-1, keepdim=True) > 1e-6
        hand_m = hand_raw.abs().sum(dim=-1, keepdim=True) > 1e-6
        pose_m = pose_raw.abs().sum(dim=-1, keepdim=True) > 1e-6

        lips_n = torch.where(lips_m, (lips_raw - self.lips_mean) / self.lips_std.clamp(min=1e-4), torch.zeros_like(lips_raw))
        hand_n = torch.where(hand_m, (hand_raw - self.hand_mean) / self.hand_std.clamp(min=1e-4), torch.zeros_like(hand_raw))
        pose_n = torch.where(pose_m, (pose_raw - self.pose_mean) / self.pose_std.clamp(min=1e-4), torch.zeros_like(pose_raw))

        lips_v = self._safe_vel(lips_n)
        hand_v = self._safe_vel(hand_n)
        pose_v = self._safe_vel(pose_n)

        wrist = hand_raw[:, :, :1, :]
        palm = torch.linalg.norm(hand_raw[:, :, 9, :] - hand_raw[:, :, 0, :], dim=-1, keepdim=True).clamp(min=0.03)
        hand_rel = torch.where(hand_m, (hand_raw - wrist) / palm.unsqueeze(-1), torch.zeros_like(hand_raw))
        hand_bones = torch.where(hand_m, (hand_raw - hand_raw[:, :, self.hand_parents, :]) / palm.unsqueeze(-1), torch.zeros_like(hand_raw))

        tips = hand_raw[:, :, self.tip_idxs, :]
        mcps = hand_raw[:, :, self.mcp_idxs, :]
        ext = torch.linalg.norm(tips - wrist, dim=-1) / palm
        curl = torch.linalg.norm(tips - mcps, dim=-1) / palm
        pairs = torch.linalg.norm(tips[:, :, self.pair_a, :] - tips[:, :, self.pair_b, :], dim=-1) / palm
        intr_20 = torch.where(
            hand_ok.unsqueeze(-1),
            torch.cat([ext, curl, pairs], dim=-1).clamp(0.0, 5.0),
            torch.zeros(B, T, 20, device=x_66_2.device, dtype=x_66_2.dtype),
        )

        lips_center = lips_n.mean(dim=2)
        hand_wrist = hand_n[:, :, 0, :]
        w2l = torch.where(
            (lips_ok & hand_ok).unsqueeze(-1),
            (hand_wrist - lips_center).clamp(-5.0, 5.0),
            torch.zeros(B, T, 2, device=x_66_2.device, dtype=x_66_2.dtype),
        )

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

    def forward(self, x_66_2: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        logits, _ = self.extract_embedding(x_66_2, valid_mask=valid_mask)
        return logits
