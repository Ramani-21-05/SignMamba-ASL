"""
Isolated 250-Class ASL Recognizer + Zero-GPU Few-Shot Custom Sign Bank.
Hot-loads checkpoints/best_signmamba_asl_250.pt (from Kaggle GISLR training) when present,
while always keeping 41-D rotation/handedness-invariant few-shot recognition active.
"""

import json
import os
from pathlib import Path
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from SignMamba_ASL.core.extractor import (
    align_gislr_tensor_to_frame,
    build_gislr_66_tensor,
    compute_intrinsic_hand_signature,
)
from SignMamba_ASL.core.mamba2_ssd import SignMambaASL250

PRODUCT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_250_CKPT = PRODUCT_ROOT / "checkpoints" / "best_signmamba_asl_250.pt"
DEFAULT_250_LABELS = PRODUCT_ROOT / "checkpoints" / "gislr_250_labels.json"
DEFAULT_PROTOTYPES_PATH = PRODUCT_ROOT / "checkpoints" / "asl_custom_prototypes.json"


class CustomASLPrototypeBank:
    """
    Persistent hybrid prototype bank storing 41-D hand articulation signatures and
    optional 576-D SignMambaASL250 neural embeddings for custom signs and GISLR-250 calibration.
    """

    def __init__(self, storage_path: Optional[Path] = None, max_samples_per_label: int = 25, rbf_tau: float = 3.5):
        self.storage_path = Path(storage_path) if storage_path is not None else DEFAULT_PROTOTYPES_PATH
        self.max_samples_per_label = max_samples_per_label
        self.rbf_tau = rbf_tau
        self.records: Dict[str, dict] = {}
        self._centroids: Dict[str, np.ndarray] = {}
        self._sample_arrays: Dict[str, np.ndarray] = {}
        self._emb_arrays: Dict[str, np.ndarray] = {}
        self._emb_centroids: Dict[str, np.ndarray] = {}
        self.load()

    @staticmethod
    def _normalize_label(label: str) -> str:
        clean = str(label).strip().lower().replace(" ", "_")
        if not clean:
            raise ValueError("Sign label must be non-empty")
        return clean

    @staticmethod
    def _validate_sig(vec: np.ndarray) -> np.ndarray:
        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
        if arr.shape[0] != 41 or not np.all(np.isfinite(arr)) or np.linalg.norm(arr) < 1e-8:
            raise ValueError("Invalid 41-D kinematic signature")
        return arr

    @staticmethod
    def _validate_emb(vec: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if vec is None:
            return None
        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
        n = float(np.linalg.norm(arr))
        if arr.shape[0] != 576 or not np.all(np.isfinite(arr)) or n < 1e-8:
            return None
        return (arr / n).astype(np.float32)

    def load(self) -> None:
        self.records, self._centroids, self._sample_arrays = {}, {}, {}
        self._emb_arrays, self._emb_centroids = {}, {}
        if not self.storage_path.exists():
            return
        with open(self.storage_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        for label, item in raw.items():
            samples = []
            for s in item.get("samples", []):
                try:
                    samples.append(self._validate_sig(np.asarray(s, dtype=np.float32)))
                except ValueError:
                    continue
            if not samples:
                continue
            embs = []
            for e in item.get("embeddings", []):
                ve = self._validate_emb(e)
                if ve is not None:
                    embs.append(ve)

            mat = np.stack(samples, axis=0)
            self.records[label] = {
                "display": item.get("display", label),
                "samples": [s.tolist() for s in samples],
                "embeddings": [e.tolist() for e in embs],
                "updated_at": item.get("updated_at", ""),
            }
            self._sample_arrays[label] = mat
            self._centroids[label] = np.mean(mat, axis=0)
            if embs:
                emat = np.stack(embs, axis=0)
                ecent = np.mean(emat, axis=0)
                ecent /= max(float(np.linalg.norm(ecent)), 1e-8)
                self._emb_arrays[label] = emat
                self._emb_centroids[label] = ecent

    def save(self) -> None:
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.storage_path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.records, f, indent=2)
        os.replace(tmp, self.storage_path)

    def enroll(
        self,
        label: str,
        sig: np.ndarray,
        display: Optional[str] = None,
        embedding: Optional[np.ndarray] = None,
    ) -> dict:
        key = self._normalize_label(label)
        vec = self._validate_sig(sig)
        emb = self._validate_emb(embedding)
        rec = self.records.get(
            key, {"display": display or label.strip(), "samples": [], "embeddings": [], "updated_at": ""}
        )
        samples = list(rec.get("samples", []))
        samples.append(vec.tolist())
        if len(samples) > self.max_samples_per_label:
            samples = samples[-self.max_samples_per_label :]

        embs = list(rec.get("embeddings", []))
        if emb is not None:
            embs.append(emb.tolist())
            if len(embs) > self.max_samples_per_label:
                embs = embs[-self.max_samples_per_label :]

        rec["samples"] = samples
        rec["embeddings"] = embs
        rec["display"] = display or rec.get("display") or label.strip()
        rec["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self.records[key] = rec
        mat = np.asarray(samples, dtype=np.float32)
        self._sample_arrays[key] = mat
        self._centroids[key] = np.mean(mat, axis=0)
        if embs:
            emat = np.asarray(embs, dtype=np.float32)
            ecent = np.mean(emat, axis=0)
            ecent /= max(float(np.linalg.norm(ecent)), 1e-8)
            self._emb_arrays[key] = emat
            self._emb_centroids[key] = ecent
        self.save()
        return {
            "label": key,
            "display": rec["display"],
            "sample_count": len(samples),
            "embedding_count": len(embs),
        }

    def delete(self, label: str) -> bool:
        key = self._normalize_label(label)
        if key not in self.records:
            return False
        self.records.pop(key, None)
        self._centroids.pop(key, None)
        self._sample_arrays.pop(key, None)
        self._emb_arrays.pop(key, None)
        self._emb_centroids.pop(key, None)
        self.save()
        return True

    def list_labels(self) -> List[dict]:
        return [
            {
                "label": k,
                "display": v.get("display", k),
                "sample_count": len(v.get("samples", [])),
                "embedding_count": len(v.get("embeddings", [])),
                "updated_at": v.get("updated_at", ""),
            }
            for k, v in sorted(self.records.items())
        ]

    def sample_count_map(self) -> Dict[str, int]:
        return {k: len(v.get("samples", [])) for k, v in self.records.items()}

    def match(self, sig: np.ndarray, query_embedding: Optional[np.ndarray] = None) -> List[dict]:
        if not self._centroids:
            return []
        q = self._validate_sig(sig)
        q_emb = self._validate_emb(query_embedding)
        results = []
        for label, mat in self._sample_arrays.items():
            d_samples = float(np.min(np.linalg.norm(mat - q[None, :], axis=1)))
            d_cent = float(np.linalg.norm(self._centroids[label] - q))
            sim41 = float(0.65 * np.exp(-d_samples / self.rbf_tau) + 0.35 * np.exp(-d_cent / self.rbf_tau))
            sim = sim41
            if q_emb is not None and label in self._emb_arrays:
                emat = self._emb_arrays[label]
                ecent = self._emb_centroids[label]
                max_s = max(0.0, float(np.max(emat @ q_emb)))
                cent_s = max(0.0, float(np.dot(ecent, q_emb)))
                sim576 = 0.65 * max_s + 0.35 * cent_s
                sim = float(0.72 * sim576 + 0.28 * sim41)
            results.append({"gloss": label, "display": self.records[label]["display"], "similarity": sim})
        results.sort(key=lambda r: r["similarity"], reverse=True)
        return results


class IsolatedASL250Engine:
    """250-Class Google GISLR SignMambaASL250 + 576-D/41-D Hybrid Calibration Engine."""

    def __init__(self, checkpoint_path: Optional[Path] = None, prototypes_path: Optional[Path] = None):
        self.device = torch.device("cpu")
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else DEFAULT_250_CKPT
        self.prototype_bank = CustomASLPrototypeBank(storage_path=prototypes_path)
        self.model: Optional[SignMambaASL250] = None
        self.idx_to_label: Dict[int, str] = {}
        self.label_to_idx: Dict[str, int] = {}
        self._norm_to_gislr: Dict[str, str] = {}
        self.ema_probs: Optional[np.ndarray] = None
        self.ema_alpha = 0.50
        self.confidence_threshold = 0.28
        self.margin_threshold = 0.06
        self.proto_threshold = 0.56
        self.calib_gate = 0.44
        self.calib_alpha = 3.0
        self.meta: dict = {"loaded_250": False, "num_classes": 0}

        if DEFAULT_250_LABELS.exists():
            with open(DEFAULT_250_LABELS, "r", encoding="utf-8") as f:
                self.label_to_idx = json.load(f)
                self._refresh_label_maps()
                self.meta["num_classes"] = len(self.idx_to_label)

        self.try_load_checkpoint()

    def _refresh_label_maps(self) -> None:
        self.idx_to_label = {int(v): str(k) for k, v in self.label_to_idx.items()}
        self._norm_to_gislr = {str(k).strip().lower().replace(" ", "_"): str(k) for k in self.label_to_idx}

    def try_load_checkpoint(self) -> bool:
        if not self.checkpoint_path.exists():
            return False
        ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        lmap = ckpt.get("label_map") or self.label_to_idx
        self.label_to_idx = dict(lmap)
        self._refresh_label_maps()
        self.model = SignMambaASL250(
            num_classes=int(ckpt.get("num_classes", len(self.idx_to_label) or 250)),
            d_model=int(ckpt.get("d_model", 288)),
            num_layers=int(ckpt.get("num_layers", 3)),
            num_heads=int(ckpt.get("num_heads", 6)),
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"], strict=True)
        self.model.eval()
        self.meta = {
            "loaded_250": True,
            "checkpoint": self.checkpoint_path.name,
            "arch": ckpt.get("arch", "SignMambaASL250"),
            "epoch": int(ckpt.get("epoch", 0)),
            "num_classes": len(self.idx_to_label),
            "val_top1": ckpt.get("val_top1"),
            "val_top5": ckpt.get("val_top5"),
            "param_count": sum(p.numel() for p in self.model.parameters()),
        }
        return True

    def reset_stream(self) -> None:
        self.ema_probs = None

    @torch.inference_mode()
    def _infer_views(self, raw_frames: List[dict], use_tta: bool = True, align_framing: bool = True):
        """Runs aligned single-view or batched 3-view TTA inference returning (probs, emb_576)."""
        if self.model is None:
            return None, None
        x0, m0 = build_gislr_66_tensor(raw_frames, target_len=64)
        if not m0.any():
            return None, None

        lips_mean = self.model.lips_mean.cpu().numpy() if align_framing else None
        if align_framing and lips_mean is not None:
            xa, ma = align_gislr_tensor_to_frame(x0, m0, lips_mean, blend=1.0)
        else:
            xa, ma = x0, m0

        if not use_tta:
            xt = torch.from_numpy(xa).unsqueeze(0).to(self.device)
            mt = torch.from_numpy(ma).unsqueeze(0).to(self.device)
            lg, feat = self.model.extract_embedding(xt, valid_mask=mt)
            probs = F.softmax(lg[0], dim=-1).cpu().numpy()
            emb = F.normalize(feat[0], dim=-1).cpu().numpy()
            return probs, emb

        xs, ms, ws = [xa], [ma], [0.55]
        if align_framing and lips_mean is not None:
            xb, mb = align_gislr_tensor_to_frame(x0, m0, lips_mean, blend=0.80)
            xs.append(xb)
            ms.append(mb)
            ws.append(0.25)
        if len(raw_frames) >= 16:
            k = max(1, int(len(raw_frames) * 0.08))
            xc, mc = build_gislr_66_tensor(raw_frames[k:-k], target_len=64)
            if mc.any():
                if align_framing and lips_mean is not None:
                    xc, mc = align_gislr_tensor_to_frame(xc, mc, lips_mean, blend=1.0)
                xs.append(xc)
                ms.append(mc)
                ws.append(0.20)

        xt = torch.from_numpy(np.stack(xs, axis=0)).to(self.device)
        mt = torch.from_numpy(np.stack(ms, axis=0)).to(self.device)
        lg, feat = self.model.extract_embedding(xt, valid_mask=mt)
        pr = F.softmax(lg, dim=-1).cpu().numpy()
        fe = F.normalize(feat, dim=-1).cpu().numpy()
        w_arr = np.asarray(ws, dtype=np.float32)[:, None]
        w_arr /= w_arr.sum()
        probs = (pr * w_arr).sum(axis=0)
        emb = (fe * w_arr).sum(axis=0)
        emb /= max(float(np.linalg.norm(emb)), 1e-8)
        return probs, emb

    def enroll_frames(self, label: str, raw_frames: List[dict], display: Optional[str] = None) -> dict:
        sig = compute_intrinsic_hand_signature(raw_frames)
        _, emb = self._infer_views(raw_frames, use_tta=True, align_framing=True)
        norm_key = CustomASLPrototypeBank._normalize_label(label)
        canonical_display = display
        if canonical_display is None and norm_key in self._norm_to_gislr:
            canonical_display = self._norm_to_gislr[norm_key]
        return self.prototype_bank.enroll(label, sig, display=canonical_display, embedding=emb)

    @torch.inference_mode()
    def predict(
        self,
        raw_frames: List[dict],
        use_ema: bool = True,
        use_tta: Optional[bool] = None,
        align_framing: bool = True,
        return_probs: bool = False,
    ) -> dict:
        t0 = time.perf_counter()
        if not raw_frames or not any(fr.get("has_hands") or fr.get("lh_raw") or fr.get("rh_raw") for fr in raw_frames):
            return {
                "gloss": "STANDBY",
                "candidate": "STANDBY",
                "accepted": False,
                "confidence": 0.0,
                "margin": 0.0,
                "source": "standby",
                "top_k": [],
                "proto_top": [],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        tta = (not use_ema) if use_tta is None else bool(use_tta)
        probs, emb_576 = self._infer_views(raw_frames, use_tta=tta, align_framing=align_framing)

        proto_matches = []
        try:
            sig = compute_intrinsic_hand_signature(raw_frames)
            proto_matches = self.prototype_bank.match(sig, query_embedding=emb_576)
        except ValueError:
            proto_matches = []

        top_k = []
        best_gloss = "STANDBY"
        conf = 0.0
        margin = 0.0
        accepted = False
        source = "fewshot_only"
        s_probs = None

        if probs is not None:
            if use_ema:
                if self.ema_probs is None or len(self.ema_probs) != len(probs):
                    self.ema_probs = probs
                else:
                    self.ema_probs = self.ema_alpha * probs + (1.0 - self.ema_alpha) * self.ema_probs
                s_probs = self.ema_probs.copy()
            else:
                s_probs = probs.copy()

            # Margin-safe gated calibration boost for any GISLR-250 signs with enrolled takes
            calibrated_winner = False
            boosted_idxs = set()
            for pm in proto_matches:
                g_key = self._norm_to_gislr.get(pm["gloss"])
                if g_key is not None and pm["similarity"] > self.calib_gate:
                    c_idx = self.label_to_idx[g_key]
                    boost = self.calib_alpha * ((pm["similarity"] - self.calib_gate) / (1.0 - self.calib_gate))
                    s_probs[c_idx] += boost
                    boosted_idxs.add(c_idx)
            if boosted_idxs:
                s_probs /= max(float(s_probs.sum()), 1e-8)

            top_idxs = np.argsort(s_probs)[::-1][:5]
            best_idx = int(top_idxs[0])
            second_idx = int(top_idxs[1]) if len(top_idxs) > 1 else best_idx
            best_gloss = self.idx_to_label.get(best_idx, f"sign_{best_idx}")
            conf = float(s_probs[best_idx])
            margin = float(conf - s_probs[second_idx])
            calibrated_winner = best_idx in boosted_idxs
            accepted = (conf >= self.confidence_threshold) and (margin >= self.margin_threshold)
            source = "gislr_250+calibrated" if calibrated_winner else "gislr_250"
            top_k = [
                {"gloss": self.idx_to_label.get(int(i), f"sign_{i}"), "prob": round(float(s_probs[i]), 4)}
                for i in top_idxs
            ]

        # Pure custom signs (not in GISLR-250) override when matching strongly
        custom_matches = [pm for pm in proto_matches if pm["gloss"] not in self._norm_to_gislr]
        if custom_matches:
            p0 = custom_matches[0]
            p_sim = float(p0["similarity"])
            if p_sim >= self.proto_threshold and (not accepted or p_sim > conf + 0.12):
                best_gloss = p0["display"]
                conf = p_sim
                margin = p_sim - (float(custom_matches[1]["similarity"]) if len(custom_matches) > 1 else 0.0)
                accepted = True
                source = "fewshot_custom"

        out = {
            "gloss": best_gloss if accepted else "STANDBY",
            "candidate": best_gloss,
            "accepted": accepted,
            "confidence": round(conf, 4),
            "margin": round(margin, 4),
            "source": source,
            "top_k": top_k,
            "proto_top": [{"gloss": p["display"], "similarity": round(p["similarity"], 4)} for p in proto_matches[:3]],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        if return_probs and s_probs is not None:
            out["probs_vector"] = s_probs
        return out
