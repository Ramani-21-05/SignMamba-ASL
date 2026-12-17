"""
2,731-Class Wide-Vocabulary ASL Recognizer & Published Baseline Comparator
using Microsoft ASL-Citizen ST-GCN (OpenHands ST-GCN, MIT License).

Used as:
  1. `wide_2731` Studio mode covering 2,731 ASL signs beyond the 250 GISLR core classes.
  2. Live Head-to-Head Baseline Comparison alongside SignMambaASL250 for Project Review evaluation.
"""

import json
from pathlib import Path
import re
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PRODUCT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STGCN_CKPT = PRODUCT_ROOT / "checkpoints" / "ASL_citizen_stgcn_weights.pt"
DEFAULT_STGCN_LABELS = PRODUCT_ROOT / "checkpoints" / "asl_citizen_2731_labels.json"

STGCN_KEYPOINTS = [
    0, 2, 5, 11, 12, 13, 14,
    33, 37, 38, 41, 42, 45, 46, 49, 50, 53,
    54, 58, 59, 62, 63, 66, 67, 70, 71, 74,
]

STGCN_GRAPH_ARGS = {
    "num_nodes": 27,
    "center": 0,
    "inward_edges": [
        [2, 0], [1, 0], [0, 3], [0, 4], [3, 5], [4, 6], [5, 7], [6, 17],
        [7, 8], [7, 9], [9, 10], [7, 11], [11, 12], [7, 13], [13, 14], [7, 15], [15, 16],
        [17, 18], [17, 19], [19, 20], [17, 21], [21, 22], [17, 23], [23, 24], [17, 25], [25, 26],
    ],
}


def _get_hop_distance(num_node: int, edges: List[List[int]], max_hop: int = 1) -> np.ndarray:
    adj = np.zeros((num_node, num_node), dtype=np.float32)
    for i, j in edges:
        adj[j, i] = 1.0
        adj[i, j] = 1.0
    hop_dis = np.full((num_node, num_node), np.inf, dtype=np.float32)
    transfer_mat = [np.linalg.matrix_power(adj, d) for d in range(max_hop + 1)]
    arrive_mat = np.stack(transfer_mat) > 0
    for d in range(max_hop, -1, -1):
        hop_dis[arrive_mat[d]] = float(d)
    return hop_dis


def _normalize_digraph(adj: np.ndarray) -> np.ndarray:
    dl = np.sum(adj, axis=0)
    n = adj.shape[0]
    dn = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        if dl[i] > 0:
            dn[i, i] = dl[i] ** (-1.0)
    return np.dot(adj, dn)


class _SpatialGraphWithPartition:
    def __init__(self, num_nodes: int, center: int, inward_edges: List[List[int]], max_hop: int = 1):
        self.num_nodes = num_nodes
        self.center = center
        edges = [[i, i] for i in range(num_nodes)] + list(inward_edges)
        hop_dis = _get_hop_distance(num_nodes, edges, max_hop=max_hop)

        valid_hop = range(0, max_hop + 1)
        adjacency = np.zeros((num_nodes, num_nodes), dtype=np.float32)
        for hop in valid_hop:
            adjacency[hop_dis == hop] = 1.0
        norm_adj = _normalize_digraph(adjacency)

        parts = []
        for hop in valid_hop:
            a_root = np.zeros((num_nodes, num_nodes), dtype=np.float32)
            a_close = np.zeros((num_nodes, num_nodes), dtype=np.float32)
            a_further = np.zeros((num_nodes, num_nodes), dtype=np.float32)
            for i in range(num_nodes):
                for j in range(num_nodes):
                    if hop_dis[j, i] == hop:
                        if hop_dis[j, center] == hop_dis[i, center]:
                            a_root[j, i] = norm_adj[j, i]
                        elif hop_dis[j, center] > hop_dis[i, center]:
                            a_close[j, i] = norm_adj[j, i]
                        else:
                            a_further[j, i] = norm_adj[j, i]
            if hop == 0:
                parts.append(a_root)
            else:
                parts.append(a_root + a_close)
                parts.append(a_further)
        self.A = np.stack(parts, axis=0).astype(np.float32)


class ConvTemporalGraphical(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv2d(in_channels, out_channels * kernel_size, kernel_size=(1, 1), bias=True)

    def forward(self, x: torch.Tensor, A: torch.Tensor):
        x = self.conv(x)
        n, kc, t, v = x.size()
        x = x.view(n, self.kernel_size, kc // self.kernel_size, t, v)
        x = torch.einsum("nkctv,kvw->nctw", (x, A))
        return x.contiguous(), A


class STGCN_BLOCK(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, dropout: float = 0.0, residual: bool = True):
        super().__init__()
        padding = ((kernel_size[0] - 1) // 2, 0)
        self.gcn = ConvTemporalGraphical(in_channels, out_channels, kernel_size[1])
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, (kernel_size[0], 1), (stride, 1), padding),
            nn.BatchNorm2d(out_channels),
            nn.Dropout(dropout, inplace=True),
        )
        if not residual:
            self.residual = lambda x: 0
        elif (in_channels == out_channels) and (stride == 1):
            self.residual = lambda x: x
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=(stride, 1)),
                nn.BatchNorm2d(out_channels),
            )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, A: torch.Tensor):
        res = self.residual(x)
        x, A = self.gcn(x, A)
        x = self.tcn(x) + res
        return self.relu(x), A


class STGCN(nn.Module):
    def __init__(self, in_channels: int, graph_args: dict, edge_importance_weighting: bool = True, n_out_features: int = 256):
        super().__init__()
        graph = _SpatialGraphWithPartition(
            num_nodes=graph_args["num_nodes"],
            center=graph_args["center"],
            inward_edges=graph_args["inward_edges"],
        )
        A = torch.tensor(graph.A, dtype=torch.float32, requires_grad=False)
        self.register_buffer("A", A)
        spatial_k = A.size(0)
        kernel_size = (9, spatial_k)
        self.n_out_features = n_out_features
        self.data_bn = nn.BatchNorm1d(in_channels * A.size(1))
        self.st_gcn_networks = nn.ModuleList(
            [
                STGCN_BLOCK(in_channels, 64, kernel_size, 1, residual=False),
                STGCN_BLOCK(64, 64, kernel_size, 1),
                STGCN_BLOCK(64, 64, kernel_size, 1),
                STGCN_BLOCK(64, 64, kernel_size, 1),
                STGCN_BLOCK(64, 128, kernel_size, 2),
                STGCN_BLOCK(128, 128, kernel_size, 1),
                STGCN_BLOCK(128, 128, kernel_size, 1),
                STGCN_BLOCK(128, 256, kernel_size, 2),
                STGCN_BLOCK(256, 256, kernel_size, 1),
                STGCN_BLOCK(256, n_out_features, kernel_size, 1),
            ]
        )
        if edge_importance_weighting:
            self.edge_importance = nn.ParameterList([nn.Parameter(torch.ones(self.A.size())) for _ in self.st_gcn_networks])
        else:
            self.edge_importance = [1] * len(self.st_gcn_networks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, T, V = x.size()
        x = x.permute(0, 3, 1, 2).contiguous().view(N, V * C, T)
        x = self.data_bn(x).view(N, V, C, T).permute(0, 2, 3, 1).contiguous()
        for gcn, imp in zip(self.st_gcn_networks, self.edge_importance):
            x, _ = gcn(x, self.A * imp)
        x = F.avg_pool2d(x, x.size()[2:])
        return x.view(N, -1)


class _FC(nn.Module):
    def __init__(self, n_features: int, num_class: int, dropout_ratio: float = 0.05):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout_ratio)
        self.classifier = nn.Linear(n_features, num_class)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.dropout(x))


class ASLCitizenSTGCNNetwork(nn.Module):
    """Exact state-dict structure matching Microsoft ASL_citizen_stgcn_weights.pt."""

    def __init__(self, num_classes: int = 2731):
        super().__init__()
        self.encoder = STGCN(in_channels=2, graph_args=STGCN_GRAPH_ARGS, edge_importance_weighting=True, n_out_features=256)
        self.decoder = _FC(n_features=256, num_class=num_classes, dropout_ratio=0.05)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def build_stgcn_27_tensor(raw_frames: List[dict], max_frames: int = 128) -> torch.Tensor:
    """Builds exact ASL-Citizen 27-keypoint (1, 2, 128, 27) tensor normalized by shoulder span."""
    T = len(raw_frames)
    arr = np.zeros((max(T, 1), 75, 2), dtype=np.float32)
    for t, fr in enumerate(raw_frames):
        if fr.get("pose_raw") is not None:
            arr[t, :33] = np.asarray(fr["pose_raw"], dtype=np.float32)[:33, :2]
        if fr.get("lh_raw") is not None:
            arr[t, 33:54] = np.asarray(fr["lh_raw"], dtype=np.float32)[:21, :2]
        if fr.get("rh_raw") is not None:
            arr[t, 54:75] = np.asarray(fr["rh_raw"], dtype=np.float32)[:21, :2]

    if T > max_frames:
        idx = np.linspace(0, T - 1, max_frames).astype(int)
        arr = arr[idx]
    elif T < max_frames:
        arr = np.pad(arr, ((0, max_frames - T), (0, 0), (0, 0)))

    sh_l = arr[:, 11, :]
    sh_r = arr[:, 12, :]
    valid_sh = np.any(sh_l != 0.0, axis=-1) & np.any(sh_r != 0.0, axis=-1)
    if np.any(valid_sh):
        center = ((sh_r[valid_sh] + sh_l[valid_sh]) * 0.5).mean(axis=0)
        mean_dist = float(np.mean(np.linalg.norm(sh_l[valid_sh] - sh_r[valid_sh], axis=-1)))
        if mean_dist > 1e-4:
            arr = (arr - center) / mean_dist

    sub = arr[:, STGCN_KEYPOINTS, :]
    return torch.from_numpy(np.transpose(sub, (2, 0, 1))).unsqueeze(0).contiguous()


class ASLCitizenSTGCNEngine:
    """2,731-Class Microsoft ASL-Citizen ST-GCN Engine (Wide Dictionary + Baseline Comparison)."""

    def __init__(self, checkpoint_path: Optional[Path] = None, labels_path: Optional[Path] = None):
        self.device = torch.device("cpu")
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else DEFAULT_STGCN_CKPT
        self.labels_path = Path(labels_path) if labels_path else DEFAULT_STGCN_LABELS
        self.model: Optional[ASLCitizenSTGCNNetwork] = None
        self.label_to_idx: Dict[str, int] = {}
        self.idx_to_label: Dict[int, str] = {}
        self.ema_probs: Optional[np.ndarray] = None
        self.ema_alpha = 0.50
        self.confidence_threshold = 0.22
        self.meta: dict = {"loaded": False, "num_classes": 0}

        if self.labels_path.exists():
            self.label_to_idx = json.loads(self.labels_path.read_text(encoding="utf-8"))
            self.idx_to_label = {int(v): str(k) for k, v in self.label_to_idx.items()}
            self.meta["num_classes"] = len(self.idx_to_label)

        self.try_load()

    def try_load(self) -> bool:
        if not self.checkpoint_path.exists() or not self.idx_to_label:
            return False
        net = ASLCitizenSTGCNNetwork(num_classes=len(self.idx_to_label))
        sd = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        net.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
        net.to(self.device).eval()
        self.model = net
        self.meta = {
            "loaded": True,
            "checkpoint": self.checkpoint_path.name,
            "arch": "OpenHands ST-GCN (Microsoft ASL-Citizen)",
            "num_classes": len(self.idx_to_label),
            "param_count": sum(p.numel() for p in self.model.parameters()),
            "reported_test_top1": 59.52,
        }
        return True

    def reset_stream(self) -> None:
        self.ema_probs = None

    @staticmethod
    def clean_gloss(gloss: str) -> str:
        return re.sub(r"\d+$", "", str(gloss or "").strip()).lower()

    @torch.inference_mode()
    def predict(self, raw_frames: List[dict], use_ema: bool = False) -> dict:
        t0 = time.perf_counter()
        if self.model is None or not raw_frames or not any(fr.get("has_hands") or fr.get("pose_raw") for fr in raw_frames):
            return {
                "gloss": "STANDBY",
                "candidate": "STANDBY",
                "raw_gloss": "STANDBY",
                "accepted": False,
                "confidence": 0.0,
                "margin": 0.0,
                "source": "standby",
                "top_k": [],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        x = build_stgcn_27_tensor(raw_frames, max_frames=128).to(self.device)
        probs = F.softmax(self.model(x)[0], dim=-1).cpu().numpy()

        if use_ema:
            if self.ema_probs is None or len(self.ema_probs) != len(probs):
                self.ema_probs = probs
            else:
                self.ema_probs = self.ema_alpha * probs + (1.0 - self.ema_alpha) * self.ema_probs
            s_probs = self.ema_probs
        else:
            s_probs = probs

        top_idxs = np.argsort(s_probs)[::-1][:5]
        best_idx = int(top_idxs[0])
        second_idx = int(top_idxs[1]) if len(top_idxs) > 1 else best_idx
        raw_gloss = self.idx_to_label.get(best_idx, f"sign_{best_idx}")
        clean = self.clean_gloss(raw_gloss)
        conf = float(s_probs[best_idx])
        margin = float(conf - s_probs[second_idx])
        accepted = conf >= self.confidence_threshold

        return {
            "gloss": clean if accepted else "STANDBY",
            "candidate": clean,
            "raw_gloss": raw_gloss,
            "accepted": accepted,
            "confidence": round(conf, 4),
            "margin": round(margin, 4),
            "source": "asl_citizen_stgcn_2731",
            "top_k": [
                {
                    "gloss": self.clean_gloss(self.idx_to_label.get(int(i), f"sign_{i}")),
                    "raw_gloss": self.idx_to_label.get(int(i), f"sign_{i}"),
                    "prob": round(float(s_probs[i]), 4),
                }
                for i in top_idxs
            ],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
