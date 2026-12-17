"""
ASL Fingerspelling Engine (24-Letter Static Landmark Net + Dynamic J/Z Motion Tracker).
Decodes A-Z letter-by-letter into words with temporal stability commit gating.
"""

from pathlib import Path
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from SignMamba_ASL.core.extractor import extract_fingerspell_vector

PRODUCT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FS_CKPT = PRODUCT_ROOT / "checkpoints" / "asl_alphabet_24.pt"


class ASLAlphabetNet(nn.Module):
    """Lightweight 104-D handshape classifier (~95k params, <0.5ms CPU)."""

    def __init__(self, in_dim: int = 104, num_classes: int = 24):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FingerspellEngine:
    """Real-time ASL Fingerspelling recognizer & word buffer."""

    def __init__(self, checkpoint_path: Optional[Path] = None):
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else DEFAULT_FS_CKPT
        self.device = torch.device("cpu")
        self.model: Optional[ASLAlphabetNet] = None
        self.idx_to_char: Dict[int, str] = {}
        self.ema_probs: Optional[np.ndarray] = None
        self.trail: List[np.ndarray] = []

        # Stability commit state
        self.streak_char: Optional[str] = None
        self.streak_count = 0
        self.last_committed: Optional[str] = None
        self.last_commit_time = 0.0
        self.word_buffer = ""
        self.meta = {"loaded": False, "num_classes": 0}
        self.try_load()

    def try_load(self) -> bool:
        if not self.checkpoint_path.exists():
            return False
        ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        cmap = ckpt["char_map"]
        self.idx_to_char = {int(v): str(k) for k, v in cmap.items()}
        self.model = ASLAlphabetNet(in_dim=int(ckpt.get("in_dim", 104)), num_classes=len(self.idx_to_char)).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"], strict=True)
        self.model.eval()
        self.meta = {
            "loaded": True,
            "checkpoint": self.checkpoint_path.name,
            "num_classes": len(self.idx_to_char),
            "val_acc": ckpt.get("val_acc"),
        }
        return True

    def reset_stream(self) -> None:
        self.ema_probs = None
        self.streak_char = None
        self.streak_count = 0
        self.trail.clear()

    def clear_word(self) -> None:
        self.word_buffer = ""
        self.last_committed = None

    def backspace(self) -> str:
        self.word_buffer = self.word_buffer[:-1]
        return self.word_buffer

    def add_space(self) -> str:
        if self.word_buffer and not self.word_buffer.endswith(" "):
            self.word_buffer += " "
        self.last_committed = None
        return self.word_buffer

    def _detect_dynamic_jz(self, char_hint: str) -> Optional[str]:
        if len(self.trail) < 10:
            return None
        pts = np.asarray(self.trail[-12:], dtype=np.float32)  # (N, 2)
        dx = float(pts[:, 0].max() - pts[:, 0].min())
        dy = float(pts[:, 1].max() - pts[:, 1].min())
        if char_hint == "I" and dy > 0.08 and (pts[-1, 1] - pts[0, 1]) > 0.04:
            return "J"
        if char_hint in ("D", "G", "X") and dx > 0.09 and dy > 0.07:
            # Check zig-zag sign reversal in horizontal velocity
            vx = np.diff(pts[:, 0])
            flips = int(np.sum((vx[1:] * vx[:-1]) < -1e-4))
            if flips >= 2:
                return "Z"
        return None

    @torch.inference_mode()
    def predict_frame(self, raw_frame: dict, auto_commit: bool = True) -> dict:
        t0 = time.perf_counter()
        if self.model is None:
            return {"letter": "STANDBY", "confidence": 0.0, "word": self.word_buffer, "accepted": False, "top_k": [], "latency_ms": 0.0}

        hand_pts = raw_frame.get("rh_raw") or raw_frame.get("lh_raw")
        is_left = raw_frame.get("rh_raw") is None and raw_frame.get("lh_raw") is not None
        if hand_pts is None or len(hand_pts) != 21:
            self.ema_probs = None
            self.streak_char = None
            self.streak_count = 0
            return {"letter": "STANDBY", "confidence": 0.0, "word": self.word_buffer, "accepted": False, "top_k": [], "latency_ms": 0.0}

        pts_arr = np.asarray(hand_pts, dtype=np.float32)
        self.trail.append(pts_arr[8, :2].copy())
        if len(self.trail) > 16:
            self.trail.pop(0)

        vec = extract_fingerspell_vector(pts_arr, is_left=is_left)
        x = torch.from_numpy(vec).unsqueeze(0).to(self.device)
        probs = F.softmax(self.model(x), dim=-1)[0].cpu().numpy()

        if self.ema_probs is None or len(self.ema_probs) != len(probs):
            self.ema_probs = probs
        else:
            self.ema_probs = 0.55 * probs + 0.45 * self.ema_probs

        idxs = np.argsort(self.ema_probs)[::-1][:4]
        letter = self.idx_to_char[int(idxs[0])]
        conf = float(self.ema_probs[int(idxs[0])])
        dyn = self._detect_dynamic_jz(letter)
        if dyn is not None:
            letter = dyn

        accepted = conf >= 0.55
        now = time.time()
        if auto_commit and accepted:
            if letter == self.streak_char:
                self.streak_count += 1
            else:
                self.streak_char = letter
                self.streak_count = 1
            if self.streak_count >= 5 and (letter != self.last_committed or (now - self.last_commit_time) > 1.3):
                self.word_buffer += letter
                self.last_committed = letter
                self.last_commit_time = now
                self.streak_count = 0

        return {
            "letter": letter if accepted else "STANDBY",
            "candidate": letter,
            "confidence": round(conf, 4),
            "accepted": accepted,
            "word": self.word_buffer,
            "top_k": [{"letter": self.idx_to_char[int(i)], "prob": round(float(self.ema_probs[int(i)]), 4)} for i in idxs],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
