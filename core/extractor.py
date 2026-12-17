"""
Self-Contained MediaPipe Tasks Extractor & Zero-Skew Feature Normalizer for SignMamba-ASL.

Produces exact training-parity representations for all three ASL engines:
  1. GISLR 250-class Isolated Tensor: (64, 66, 2) + valid_mask (64,)
     [40 Lips + 21 Dominant Hand + 5 Dominant Arm Pose, mirrored to left-dominant at x=0.50].
  2. MoGloss 348-D Continuous Holistic Tensor: (T, 348)
     [LH(126) + RH(126) + Body(40) + Face(56)] matching Phase 1B/1C checkpoints.
  3. Fingerspelling 93-D Intrinsic Hand Vector + 41-D Few-Shot Signature.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import threading

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / "models"

# Exact 40 lip indices from Google GISLR / markwijkhuizen preprocessing
GISLR_LIPS_IDX = np.array(
    [
        61, 185, 40, 39, 37, 0, 267, 269, 270, 409,
        291, 146, 91, 181, 84, 17, 314, 405, 321, 375,
        78, 191, 80, 81, 82, 13, 312, 311, 310, 415,
        95, 88, 178, 87, 14, 317, 402, 318, 324, 308,
    ],
    dtype=np.int32,
)
# Pose indices in MediaPipe 33-joint pose matching GISLR [502, 504, 506, 508, 510] - 489
GISLR_LEFT_POSE_IDX = np.array([13, 15, 17, 19, 21], dtype=np.int32)
GISLR_RIGHT_POSE_IDX = np.array([14, 16, 18, 20, 22], dtype=np.int32)

# MoGloss 13-point face mesh subset and 9 upper-body pose indices
MOGLOSS_FACE_IDX = [69, 168, 156, 118, 54, 299, 347, 336, 301, 164, 212, 432, 18]
UPPER_POSE_IDX = [0, 11, 12, 13, 14, 15, 16, 23, 24]
TOTAL_HOLISTIC_DIM = 348

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15),
    (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
]

NMM_MOODS = ["STATEMENT", "QUESTION", "NEGATION", "URGENT"]


def extract_facial_nmm(face_pts: Optional[np.ndarray], pose_pts: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Extracts interpretable ASL Non-Manual Marker cues (eyebrow raise, brow furrow, mouth open, head tilt)."""
    out = {"brow_raise": 0.0, "brow_furrow": 0.0, "mouth_open": 0.0, "head_tilt": 0.0, "face_present": 0.0}
    if face_pts is None or len(face_pts) < 468:
        return out
    pts = np.asarray(face_pts, dtype=np.float32)
    eye_span = max(float(np.linalg.norm(pts[33, :2] - pts[263, :2])), 0.04)
    # Eyebrow elevation above eye centers (smaller image y = higher brow)
    l_brow_y = float(np.mean(pts[[70, 63, 105, 66, 107], 1]))
    r_brow_y = float(np.mean(pts[[336, 296, 334, 293, 300], 1]))
    l_eye_y = float(pts[159, 1])
    r_eye_y = float(pts[386, 1])
    brow_elev = ((l_eye_y - l_brow_y) + (r_eye_y - r_brow_y)) * 0.5 / eye_span
    # Inner brow distance (small = furrowed)
    brow_gap = float(np.linalg.norm(pts[107, :2] - pts[336, :2])) / eye_span
    # Mouth vertical aperture
    mouth_open = float(np.linalg.norm(pts[13, :2] - pts[14, :2])) / eye_span
    # Head lateral roll
    dx = float(pts[263, 0] - pts[33, 0])
    dy = float(pts[263, 1] - pts[33, 1])
    head_tilt = float(np.arctan2(dy, max(abs(dx), 1e-4)))

    out["brow_raise"] = round(brow_elev, 4)
    out["brow_furrow"] = round(max(0.0, 0.55 - brow_gap), 4)
    out["mouth_open"] = round(mouth_open, 4)
    out["head_tilt"] = round(head_tilt, 4)
    out["face_present"] = 1.0
    return out


def infer_asl_mood_from_nmm(nmm_list: List[Dict[str, float]]) -> Tuple[str, float]:
    """Maps a clip's ASL facial Non-Manual Markers to grammatical mood."""
    valid = [n for n in nmm_list if n.get("face_present", 0.0) > 0.5]
    if not valid:
        return "STATEMENT", 0.5
    max_raise = max(n["brow_raise"] for n in valid)
    max_furrow = max(n["brow_furrow"] for n in valid)
    max_mouth = max(n["mouth_open"] for n in valid)
    tilts = [n["head_tilt"] for n in valid]
    tilt_swing = max(tilts) - min(tilts)

    if max_furrow >= 0.16 and tilt_swing >= 0.12:
        return "NEGATION", round(min(0.95, 0.60 + max_furrow), 3)
    if max_raise >= 0.34 or (max_furrow >= 0.15 and max_raise >= 0.25):
        return "QUESTION", round(min(0.95, 0.55 + max_raise * 0.8), 3)
    if max_mouth >= 0.28 and max_raise >= 0.27:
        return "URGENT", round(min(0.95, 0.55 + max_mouth * 0.7), 3)
    return "STATEMENT", 0.75


def build_gislr_66_tensor(raw_frames: List[dict], target_len: int = 64) -> Tuple[np.ndarray, np.ndarray]:
    """
    Converts a list of raw frame dicts ({pose_raw, lh_raw, rh_raw, face_raw}) into exact
    markwijkhuizen/gislr-dataset-public parity: (target_len, 66, 2) float32 + valid_mask (target_len,).
    """
    if not raw_frames:
        return np.zeros((target_len, 66, 2), dtype=np.float32), np.zeros((target_len,), dtype=bool)

    T0 = len(raw_frames)
    lh_all = np.zeros((T0, 21, 2), dtype=np.float32)
    rh_all = np.zeros((T0, 21, 2), dtype=np.float32)
    lips_all = np.zeros((T0, 40, 2), dtype=np.float32)
    pose_all = np.zeros((T0, 33, 2), dtype=np.float32)

    lh_count = 0
    rh_count = 0
    for t, fr in enumerate(raw_frames):
        lh = fr.get("lh_raw")
        if lh is not None and len(lh) == 21:
            lh_all[t] = np.asarray(lh, dtype=np.float32)[:, :2]
            lh_count += 1
        rh = fr.get("rh_raw")
        if rh is not None and len(rh) == 21:
            rh_all[t] = np.asarray(rh, dtype=np.float32)[:, :2]
            rh_count += 1
        face = fr.get("face_raw")
        if face is not None and len(face) >= 468:
            lips_all[t] = np.asarray(face, dtype=np.float32)[GISLR_LIPS_IDX, :2]
        pose = fr.get("pose_raw")
        if pose is not None and len(pose) >= 25:
            pose_all[t] = np.asarray(pose, dtype=np.float32)[:33, :2]

    left_dominant = lh_count >= rh_count
    dom_hand = lh_all if left_dominant else rh_all
    active_idx = np.where(np.any(dom_hand != 0.0, axis=(1, 2)))[0]
    if len(active_idx) == 0:
        # Fallback to whichever hand had frames
        other_hand = rh_all if left_dominant else lh_all
        active_idx = np.where(np.any(other_hand != 0.0, axis=(1, 2)))[0]
        if len(active_idx) == 0:
            return np.zeros((target_len, 66, 2), dtype=np.float32), np.zeros((target_len,), dtype=bool)
        left_dominant = not left_dominant
        dom_hand = other_hand

    lips_sel = lips_all[active_idx]
    hand_sel = dom_hand[active_idx]
    pose_idx = GISLR_LEFT_POSE_IDX if left_dominant else GISLR_RIGHT_POSE_IDX
    pose_sel = pose_all[active_idx][:, pose_idx, :]

    # Mirror right-dominant hands & pose across x=0.50 to match left-dominant GISLR normalization
    if not left_dominant:
        hand_nz = np.any(hand_sel != 0.0, axis=-1)
        pose_nz = np.any(pose_sel != 0.0, axis=-1)
        hand_sel[..., 0] = np.where(hand_nz, 1.0 - hand_sel[..., 0], 0.0)
        pose_sel[..., 0] = np.where(pose_nz, 1.0 - pose_sel[..., 0], 0.0)

    seq_66 = np.concatenate([lips_sel, hand_sel, pose_sel], axis=1).astype(np.float32)  # (N, 66, 2)
    N = len(seq_66)
    out = np.zeros((target_len, 66, 2), dtype=np.float32)
    mask = np.zeros((target_len,), dtype=bool)
    if N <= target_len:
        out[:N] = seq_66
        mask[:N] = True
    else:
        idx = np.linspace(0, N - 1, target_len).astype(int)
        out[:] = seq_66[idx]
        mask[:] = True
    return out, mask


def align_gislr_tensor_to_frame(
    x_np: np.ndarray,
    mask_np: np.ndarray,
    lips_mean: np.ndarray,
    blend: float = 1.0,
    scale_clip: Tuple[float, float] = (0.65, 2.60),
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Aligns a (T, 66, 2) GISLR tensor to the training portrait lip-box geometry (center & scale),
    correcting aspect-ratio and camera-distance skew on landscape webcams and WLASL clips.
    """
    x = np.asarray(x_np, dtype=np.float32).copy()
    valid = np.where(mask_np)[0]
    if len(valid) == 0 or lips_mean is None or len(lips_mean) != 40:
        return x, mask_np

    lips = x[valid, :40, :]
    widths = [float(lips[t, :, 0].max() - lips[t, :, 0].min()) for t in range(len(lips)) if np.all(lips[t] != 0.0)]
    heights = [float(lips[t, :, 1].max() - lips[t, :, 1].min()) for t in range(len(lips)) if np.all(lips[t] != 0.0)]
    lm = np.any(lips != 0.0, axis=-1)
    if not np.any(lm) or not widths or not heights:
        return x, mask_np

    ref_lips = np.asarray(lips_mean, dtype=np.float32)
    ref_center = ref_lips.mean(axis=0)
    ref_w = float(ref_lips[:, 0].max() - ref_lips[:, 0].min())
    ref_h = float(ref_lips[:, 1].max() - ref_lips[:, 1].min())

    cx = float(lips[lm][:, 0].mean())
    cy = float(lips[lm][:, 1].mean())
    sx = float(np.clip(ref_w / max(float(np.median(widths)), 0.015), scale_clip[0], scale_clip[1]))
    sy = float(np.clip(ref_h / max(float(np.median(heights)), 0.008), scale_clip[0], scale_clip[1]))
    # Bound vertical/horizontal ratio so extreme mouth opening cannot warp hand trajectories
    sy = float(np.clip(sy, 0.50 * sx, 1.50 * sx))

    nz = np.any(x != 0.0, axis=-1, keepdims=True)
    aligned = (x - np.array([cx, cy], dtype=np.float32)) * np.array([sx, sy], dtype=np.float32) + ref_center
    res = float(blend) * aligned + (1.0 - float(blend)) * x
    return np.where(nz, res, 0.0).astype(np.float32), mask_np


def _clean_xy(arr: Optional[np.ndarray], T: int, J: int) -> Tuple[np.ndarray, np.ndarray]:
    out = np.zeros((T, J, 2), dtype=np.float32)
    valid_frames = np.zeros((T,), dtype=np.float32)
    if arr is None or len(arr) == 0:
        return out, valid_frames
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim != 3 or a.shape[0] != T or a.shape[2] < 2:
        return out, valid_frames
    j_take = min(J, a.shape[1])
    xy = a[:, :j_take, :2]
    finite_pt = np.isfinite(xy).all(axis=-1)
    nonzero_pt = np.any(np.where(finite_pt[..., None], xy, 0.0) != 0.0, axis=-1)
    ok_pt = finite_pt & nonzero_pt
    out[:, :j_take, :] = np.where(ok_pt[..., None], xy, 0.0)
    valid_frames = np.any(ok_pt, axis=-1).astype(np.float32)
    return out, valid_frames


def extract_holistic_region_features(
    pose: Optional[np.ndarray],
    lhand: Optional[np.ndarray],
    rhand: Optional[np.ndarray],
    face: Optional[np.ndarray],
    max_frames: Optional[int] = None,
) -> np.ndarray:
    """
    Converts raw MediaPipe sequences into unified (T, 348) float32 features matching
    MoGloss / RecursiveSignMambaTranslator checkpoints.
    """
    ref_len = 0
    for item in (pose, lhand, rhand, face):
        if item is not None and len(item) > 0:
            ref_len = len(item)
            break
    if ref_len == 0:
        return np.zeros((1, TOTAL_HOLISTIC_DIM), dtype=np.float32)

    if max_frames is not None and ref_len > max_frames:
        idx = np.linspace(0, ref_len - 1, max_frames).astype(int)
        pose = pose[idx] if pose is not None else None
        lhand = lhand[idx] if lhand is not None else None
        rhand = rhand[idx] if rhand is not None else None
        face = face[idx] if face is not None else None
        T = max_frames
    else:
        T = ref_len

    pose_xy, pose_ok = _clean_xy(pose, T, 25)
    lh_xy, lh_ok = _clean_xy(lhand, T, 21)
    rh_xy, rh_ok = _clean_xy(rhand, T, 21)

    if face is not None and np.asarray(face).ndim == 3 and np.asarray(face).shape[1] >= 468:
        face_sub = np.asarray(face, dtype=np.float32)[:, MOGLOSS_FACE_IDX, :2]
    else:
        face_sub = face
    face_xy, face_ok = _clean_xy(face_sub, T, 13)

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

    def _norm(pts: np.ndarray) -> np.ndarray:
        mask = np.any(pts != 0.0, axis=-1, keepdims=True)
        return np.clip(
            np.where(mask, (pts - torso_mid[:, None, :]) / torso_scale[:, None, :], 0.0), -6.0, 6.0
        ).astype(np.float32)

    pose_n, lh_n, rh_n, face_n = _norm(pose_xy), _norm(lh_xy), _norm(rh_xy), _norm(face_xy)

    def _vel(pts: np.ndarray) -> np.ndarray:
        v = np.zeros_like(pts)
        if T > 1:
            both = np.any(pts[1:] != 0.0, axis=-1, keepdims=True) & np.any(pts[:-1] != 0.0, axis=-1, keepdims=True)
            v[1:] = np.where(both, pts[1:] - pts[:-1], 0.0)
        return np.clip(v, -3.0, 3.0).astype(np.float32)

    def _hand_block(h_n: np.ndarray) -> np.ndarray:
        h_mask = np.any(h_n != 0.0, axis=-1, keepdims=True)
        h_rel = np.where(h_mask, h_n - h_n[:, :1, :], 0.0)
        h_vel = _vel(h_n)
        return np.concatenate([h_n.reshape(T, -1), h_rel.reshape(T, -1), h_vel.reshape(T, -1)], axis=-1)

    lh_feat, rh_feat = _hand_block(lh_n), _hand_block(rh_n)

    body_pts = pose_n[:, UPPER_POSE_IDX, :]
    body_vel = _vel(body_pts)
    nose = pose_n[:, 0, :]
    nose_ok = np.any(nose != 0.0, axis=-1, keepdims=True)
    lh_wrist = np.where(lh_ok[:, None] > 0.5, lh_n[:, 0, :], pose_n[:, 15, :])
    rh_wrist = np.where(rh_ok[:, None] > 0.5, rh_n[:, 0, :], pose_n[:, 16, :])
    lw_to_nose = np.where(nose_ok & np.any(lh_wrist != 0.0, axis=-1, keepdims=True), lh_wrist - nose, 0.0)
    rw_to_nose = np.where(nose_ok & np.any(rh_wrist != 0.0, axis=-1, keepdims=True), rh_wrist - nose, 0.0)
    body_feat = np.concatenate([body_pts.reshape(T, -1), body_vel.reshape(T, -1), lw_to_nose, rw_to_nose], axis=-1)

    face_mask = np.any(face_n != 0.0, axis=-1, keepdims=True)
    face_anchor = np.where(nose_ok[:, None, :], nose[:, None, :], 0.0)
    face_rel = np.where(face_mask, face_n - face_anchor, 0.0)
    face_vel = _vel(face_rel)
    pres = np.stack([pose_ok, lh_ok, rh_ok, face_ok], axis=-1).astype(np.float32)
    face_feat = np.concatenate([face_rel.reshape(T, -1), face_vel.reshape(T, -1), pres], axis=-1)

    feats = np.concatenate([lh_feat, rh_feat, body_feat, face_feat], axis=-1).astype(np.float32)
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def resample_raw_frames_to_fps(
    raw_frames: List[dict],
    target_fps: float = 25.0,
    min_frames: int = 8,
    max_frames: int = 192,
) -> List[dict]:
    """Resamples timestamped live frames to a uniform target FPS matching MoGloss clips."""
    if len(raw_frames) < 4:
        return raw_frames
    ts = [fr.get("ts") for fr in raw_frames]
    if any(t is None for t in ts):
        return raw_frames
    t0 = float(ts[0])
    t1 = float(ts[-1])
    dur = t1 - t0
    if dur <= 0.15:
        return raw_frames
    n_target = int(np.clip(round(dur * target_fps), min_frames, max_frames))
    if n_target == len(raw_frames):
        return raw_frames
    ts_arr = np.asarray(ts, dtype=np.float64)
    grid = np.linspace(t0, t1, n_target)
    idxs = np.clip(np.searchsorted(ts_arr, grid, side="left"), 0, len(raw_frames) - 1)
    return [raw_frames[int(i)] for i in idxs]


def raw_frames_to_holistic_arrays(
    raw_frames: List[dict],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Converts a list of frame landmark dicts into (pose, lhand, rhand, face) arrays for holistic extraction."""
    T = len(raw_frames)
    pose = np.zeros((T, 33, 3), dtype=np.float32)
    lhand = np.zeros((T, 21, 3), dtype=np.float32)
    rhand = np.zeros((T, 21, 3), dtype=np.float32)
    face = np.zeros((T, 478, 3), dtype=np.float32)
    for t, fr in enumerate(raw_frames):
        if fr.get("pose_raw") is not None:
            p = np.asarray(fr["pose_raw"], dtype=np.float32)
            pose[t, : min(33, len(p)), :3] = p[:33, :3]
        if fr.get("lh_raw") is not None:
            lh = np.asarray(fr["lh_raw"], dtype=np.float32)
            lhand[t, : min(21, len(lh)), :3] = lh[:21, :3]
        if fr.get("rh_raw") is not None:
            rh = np.asarray(fr["rh_raw"], dtype=np.float32)
            rhand[t, : min(21, len(rh)), :3] = rh[:21, :3]
        if fr.get("face_raw") is not None:
            fc = np.asarray(fr["face_raw"], dtype=np.float32)
            face[t, : min(478, len(fc)), :3] = fc[:478, :3]
    return pose, lhand, rhand, face


def compute_intrinsic_hand_signature(raw_frames: List[dict]) -> np.ndarray:
    """
    41-D rotation-, scale-, and handedness-invariant finger articulation descriptor
    used for zero-GPU few-shot custom ASL sign enrollment.
    """
    if not raw_frames:
        raise ValueError("Empty frame list")
    T = len(raw_frames)
    lh = np.zeros((T, 21, 3), dtype=np.float32)
    rh = np.zeros((T, 21, 3), dtype=np.float32)
    for t, fr in enumerate(raw_frames):
        if fr.get("lh_raw") is not None:
            lh[t] = np.asarray(fr["lh_raw"], dtype=np.float32)[:21, :3]
        if fr.get("rh_raw") is not None:
            rh[t] = np.asarray(fr["rh_raw"], dtype=np.float32)[:21, :3]

    idx = np.linspace(0, T - 1, 32).astype(int)
    lh, rh = lh[idx], rh[idx]
    lh_n = int(np.sum(np.any(lh != 0.0, axis=(1, 2))))
    rh_n = int(np.sum(np.any(rh != 0.0, axis=(1, 2))))
    if lh_n == 0 and rh_n == 0:
        raise ValueError("No valid hand landmarks present in sequence")

    dom = lh if lh_n > rh_n else rh
    act = np.any(dom != 0.0, axis=(1, 2))
    tips = (4, 8, 12, 16, 20)
    mcps = (2, 5, 9, 13, 17)

    feats = []
    for t in np.where(act)[0]:
        pts = dom[t]
        wrist = pts[0]
        palm = max(float(np.linalg.norm(pts[9] - wrist)), 0.05)
        ext = [float(np.linalg.norm(pts[i] - wrist)) / palm for i in tips]
        curl = [float(np.linalg.norm(pts[i] - pts[m])) / palm for i, m in zip(tips, mcps)]
        pairs = [
            float(np.linalg.norm(pts[tips[a]] - pts[tips[b]])) / palm
            for a in range(5)
            for b in range(a + 1, 5)
        ]
        feats.append(ext + curl + pairs)

    f_arr = np.asarray(feats, dtype=np.float32)
    bi_ratio = float(min(lh_n, rh_n)) / max(float(max(lh_n, rh_n)), 1.0)
    return np.concatenate([np.mean(f_arr, axis=0), np.std(f_arr, axis=0), [bi_ratio]], axis=0).astype(np.float32)


def extract_fingerspell_vector(hand_21: np.ndarray, is_left: bool = False) -> np.ndarray:
    """
    Extracts an exact 104-D handshape descriptor from a single frame's (21, >=2) landmarks:
      - 42 wrist-centered & palm-normalized (x, y) coords (mirrored if left hand for handedness invariance)
      - 42 normalized parent-to-child bone vectors (21 * 2)
      - 20 tip/curl/pairwise fingertip distances / palm_scale
    """
    pts = np.asarray(hand_21, dtype=np.float32)[:, :2].copy()
    if is_left:
        pts[:, 0] = 1.0 - pts[:, 0]
    wrist = pts[0:1]
    palm = max(float(np.linalg.norm(pts[9] - pts[0])), 0.03)
    rel = ((pts - wrist) / palm).astype(np.float32)
    parents = [0, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19]
    bones = ((pts - pts[parents]) / palm).astype(np.float32)
    tips = (4, 8, 12, 16, 20)
    mcps = (2, 5, 9, 13, 17)
    ext = [float(np.linalg.norm(pts[i] - pts[0])) / palm for i in tips]
    curl = [float(np.linalg.norm(pts[i] - pts[m])) / palm for i, m in zip(tips, mcps)]
    pairs = [
        float(np.linalg.norm(pts[tips[a]] - pts[tips[b]])) / palm
        for a in range(5)
        for b in range(a + 1, 5)
    ]
    intr = np.asarray(ext + curl + pairs, dtype=np.float32)
    return np.concatenate([rel.reshape(-1), bones.reshape(-1), intr], axis=0).astype(np.float32)


class ASLLandmarkExtractor:
    """
    Self-contained MediaPipe Tasks extractor (HandLandmarker + PoseLandmarker + FaceLandmarker)
    loaded strictly from local SignMamba_ASL/models/.
    """

    def __init__(self, model_dir: Optional[Path] = None, hand_only: bool = False):
        self.model_dir = Path(model_dir) if model_dir is not None else DEFAULT_MODEL_DIR
        self._lock = threading.Lock()
        self.hand_only = hand_only

        hand_path = str(self.model_dir / "hand_landmarker.task")
        self.hand_detector = mp_vision.HandLandmarker.create_from_options(
            mp_vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=hand_path),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_hands=2,
                min_hand_detection_confidence=0.35,
                min_hand_presence_confidence=0.35,
            )
        )

        self.pose_detector = None
        self.face_detector = None
        if not hand_only:
            pose_path = str(self.model_dir / "pose_landmarker.task")
            face_path = str(self.model_dir / "face_landmarker.task")
            self.pose_detector = mp_vision.PoseLandmarker.create_from_options(
                mp_vision.PoseLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=pose_path),
                    running_mode=mp_vision.RunningMode.IMAGE,
                    min_pose_detection_confidence=0.35,
                )
            )
            self.face_detector = mp_vision.FaceLandmarker.create_from_options(
                mp_vision.FaceLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=face_path),
                    running_mode=mp_vision.RunningMode.IMAGE,
                    num_faces=1,
                    min_face_detection_confidence=0.35,
                )
            )

        self.last_lh_pts = None
        self.last_rh_pts = None
        self.lh_lost = 0
        self.rh_lost = 0

    def reset_temporal(self) -> None:
        self.last_lh_pts = None
        self.last_rh_pts = None
        self.lh_lost = 0
        self.rh_lost = 0

    def extract_from_bgr(self, frame_bgr: np.ndarray) -> dict:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        with self._lock:
            hand_res = self.hand_detector.detect(mp_img)
            pose_res = self.pose_detector.detect(mp_img) if self.pose_detector is not None else None
            face_res = self.face_detector.detect(mp_img) if self.face_detector is not None else None

        pose_pts = None
        pose_lw = None
        pose_rw = None
        if pose_res is not None and pose_res.pose_landmarks and len(pose_res.pose_landmarks) > 0:
            pose_pts = [[lm.x, lm.y, lm.z] for lm in pose_res.pose_landmarks[0]]
            if len(pose_pts) > 16:
                pose_lw = pose_pts[15]
                pose_rw = pose_pts[16]

        face_pts = None
        if face_res is not None and face_res.face_landmarks and len(face_res.face_landmarks) > 0:
            face_pts = [[lm.x, lm.y, lm.z] for lm in face_res.face_landmarks[0]]

        lh_pts = None
        rh_pts = None
        hand_cats = {}
        if hand_res.hand_landmarks:
            for idx, hand in enumerate(hand_res.hand_landmarks):
                hw = [hand[0].x, hand[0].y, hand[0].z]
                pts = [[lm.x, lm.y, lm.z] for lm in hand]
                cat = "Right"
                if hand_res.handedness and idx < len(hand_res.handedness):
                    cat = hand_res.handedness[idx][0].category_name

                assigned = False
                if pose_lw is not None and pose_rw is not None:
                    d_lw = (hw[0] - pose_lw[0]) ** 2 + (hw[1] - pose_lw[1]) ** 2
                    d_rw = (hw[0] - pose_rw[0]) ** 2 + (hw[1] - pose_rw[1]) ** 2
                    if d_lw < d_rw and lh_pts is None and d_lw < 0.22:
                        lh_pts = pts
                        hand_cats["lh"] = "Left"
                        assigned = True
                    elif d_rw <= d_lw and rh_pts is None and d_rw < 0.22:
                        rh_pts = pts
                        hand_cats["rh"] = "Right"
                        assigned = True

                if not assigned:
                    if cat == "Left" and lh_pts is None:
                        lh_pts = pts
                        hand_cats["lh"] = "Left"
                    elif rh_pts is None:
                        rh_pts = pts
                        hand_cats["rh"] = "Right"
                    elif lh_pts is None:
                        lh_pts = pts
                        hand_cats["lh"] = cat

        # Short persistence across 2-frame motion blur drops
        if lh_pts is not None:
            self.last_lh_pts = lh_pts
            self.lh_lost = 0
        else:
            self.lh_lost += 1
            if self.lh_lost <= 2 and self.last_lh_pts is not None and pose_lw is not None and pose_lw[1] < 0.85:
                lh_pts = self.last_lh_pts

        if rh_pts is not None:
            self.last_rh_pts = rh_pts
            self.rh_lost = 0
        else:
            self.rh_lost += 1
            if self.rh_lost <= 2 and self.last_rh_pts is not None and pose_rw is not None and pose_rw[1] < 0.85:
                rh_pts = self.last_rh_pts

        nmm = extract_facial_nmm(face_pts, pose_pts)
        face_vis = {}
        if face_pts is not None and len(face_pts) >= 468:
            face_vis = {
                "lips": [face_pts[i][:2] for i in GISLR_LIPS_IDX[::2]],
                "left_brow": [face_pts[i][:2] for i in [70, 63, 105, 66, 107]],
                "right_brow": [face_pts[i][:2] for i in [336, 296, 334, 293, 300]],
                "nose": face_pts[1][:2],
            }

        return {
            "lh_raw": lh_pts,
            "rh_raw": rh_pts,
            "pose_raw": pose_pts,
            "face_raw": face_pts,
            "hand_cats": hand_cats,
            "nmm": nmm,
            "face_vis": face_vis,
            "has_hands": bool(lh_pts is not None or rh_pts is not None),
        }
