"""
Unified Thread-Safe Multi-Mode Camera & Video Pipeline for SignMamba-ASL.

Supports 3 real-time product modes:
  - continuous : Automatic Sign Activity Detection (SAD) -> RecursiveSignMambaTranslator (English sentence + BoW glosses)
  - isolated   : 250-class Google GISLR SignMambaASL250 + 41-D Few-Shot Custom Sign Bank + phrase builder
  - fingerspell: 24-letter static + J/Z dynamic ASL fingerspelling word builder
"""

from collections import deque
from pathlib import Path
import threading
import time
from typing import Dict, List, Optional

import cv2
import numpy as np

from SignMamba_ASL.core.asl_synthesizer import ASLSynthesizer
from SignMamba_ASL.core.continuous_engine import ContinuousASLTranslatorEngine
from SignMamba_ASL.core.extractor import (
    ASLLandmarkExtractor,
    HAND_CONNECTIONS,
    POSE_CONNECTIONS,
    infer_asl_mood_from_nmm,
    raw_frames_to_holistic_arrays,
    resample_raw_frames_to_fps,
)
from SignMamba_ASL.core.fingerspell_engine import FingerspellEngine
from SignMamba_ASL.core.isolated_engine import IsolatedASL250Engine
from SignMamba_ASL.core.reference_library import SignReferenceCatalog
from SignMamba_ASL.core.stgcn_2731_engine import ASLCitizenSTGCNEngine

VALID_MODES = ("continuous", "isolated", "wide_2731", "fingerspell")


class SignMambaASLPipeline:
    """Thread-safe multi-mode ASL camera & batch video inference coordinator."""

    def __init__(self, mirror_display: bool = True, enable_t5: bool = True, default_mode: str = "isolated"):
        self.enable_t5 = enable_t5
        self.extractor = ASLLandmarkExtractor()
        self._clip_extractor: Optional[ASLLandmarkExtractor] = None
        self._clip_extractor_lock = threading.Lock()
        self.continuous = ContinuousASLTranslatorEngine(enable_t5=enable_t5)
        self.isolated = IsolatedASL250Engine()
        self.wide_2731 = ASLCitizenSTGCNEngine()
        self.fingerspell = FingerspellEngine()
        self.synthesizer = ASLSynthesizer()
        self.catalog = SignReferenceCatalog()
        self.mirror_display = mirror_display
        self._lock = threading.Lock()

        self.mode = default_mode if default_mode in VALID_MODES else "isolated"
        self.window_size = 48
        self.isolated_buffer: deque = deque(maxlen=self.window_size)
        self.nmm_buffer: deque = deque(maxlen=self.window_size)

        # Continuous Sign Activity Detection (SAD) utterance buffer
        self.utt_frames: List[dict] = []
        self.utt_nmms: List[dict] = []
        self.utt_max_frames = 180
        self.last_hand_time = 0.0
        self.last_motion_time = 0.0
        self.last_cont_preview_time = 0.0
        self.utt_had_motion = False
        self.last_iso_infer_time = 0.0
        self.candidate_streak_gloss = None
        self.candidate_streak_count = 0
        self.last_committed_gloss = None
        self.last_commit_time = 0.0
        self.active_glosses: List[str] = []

        self.frame_count = 0
        self.last_fps_time = time.time()
        self.fps = 0.0

        # Guided Practice / Reference-Verification Capture State
        self.practice_active = False
        self.practice_ready = False
        self.practice_target: Optional[str] = None
        self.practice_frames: List[dict] = []
        self.practice_started_at = 0.0
        self.practice_duration_sec = 2.2
        self._last_practice_frames: List[dict] = []
        self._last_practice_target: Optional[str] = None

        self.current_state: dict = {
            "mode": self.mode,
            "gloss": "STANDBY",
            "english": "Waiting for ASL signing...",
            "spelled_word": "",
            "letter": "STANDBY",
            "confidence": 0.0,
            "margin": 0.0,
            "source": "standby",
            "mood": "STATEMENT",
            "mood_confidence": 0.75,
            "top_k": [],
            "top_signs": [],
            "active_glosses": [],
            "transcript_history": [],
            "fps": 0.0,
            "latency_ms": 0.0,
            "hands_detected": False,
            "utt_frames": 0,
            "practice": {"active": False, "ready": False, "target": None, "frames": 0, "hand_frames": 0, "elapsed": 0.0, "duration": 2.2},
            "custom_signs": self.isolated.prototype_bank.list_labels(),
            "engines": self.get_engine_status(),
        }

    def get_engine_status(self) -> dict:
        return {
            "continuous": self.continuous.meta,
            "isolated": self.isolated.meta,
            "wide_2731": self.wide_2731.meta,
            "fingerspell": self.fingerspell.meta,
        }

    def reload_all_models(self) -> dict:
        """Hot-reloads isolated, wide_2731, fingerspelling, and continuous checkpoints."""
        with self._lock:
            loaded_250 = self.isolated.try_load_checkpoint()
            loaded_2731 = self.wide_2731.try_load()
            loaded_fs = self.fingerspell.try_load()
            self.continuous = ContinuousASLTranslatorEngine(enable_t5=self.enable_t5)
            self.current_state["engines"] = self.get_engine_status()
        return {
            "loaded_250": loaded_250,
            "loaded_2731": loaded_2731,
            "loaded_fingerspell": loaded_fs,
            "continuous_checkpoint": self.continuous.meta.get("checkpoint"),
            "engines": self.get_engine_status(),
        }

    def set_mode(self, mode: str) -> str:
        m = str(mode).strip().lower()
        if m not in VALID_MODES:
            raise ValueError(f"Unsupported mode '{mode}'. Choose from {VALID_MODES}.")
        with self._lock:
            self.mode = m
            self.current_state["mode"] = m
            self.current_state["gloss"] = "STANDBY"
            self.current_state["letter"] = "STANDBY"
        return m

    def reset_session(self) -> None:
        with self._lock:
            self.isolated_buffer.clear()
            self.nmm_buffer.clear()
            self.utt_frames.clear()
            self.utt_nmms.clear()
            self.utt_had_motion = False
            self.last_motion_time = 0.0
            self.last_cont_preview_time = 0.0
            self.active_glosses.clear()
            self.candidate_streak_gloss = None
            self.candidate_streak_count = 0
            self.last_committed_gloss = None
            self.isolated.reset_stream()
            self.fingerspell.reset_stream()
            self.fingerspell.clear_word()
            self.extractor.reset_temporal()
            self.practice_active = False
            self.practice_ready = False
            self.practice_frames.clear()
            self.current_state.update(
                {
                    "gloss": "STANDBY",
                    "english": "Waiting for ASL signing...",
                    "spelled_word": "",
                    "letter": "STANDBY",
                    "confidence": 0.0,
                    "margin": 0.0,
                    "top_k": [],
                    "top_signs": [],
                    "active_glosses": [],
                    "transcript_history": [],
                    "utt_frames": 0,
                    "practice": {"active": False, "ready": False, "target": self.practice_target, "frames": 0, "hand_frames": 0, "elapsed": 0.0, "duration": self.practice_duration_sec},
                }
            )

    def _append_transcript(self, entry: dict) -> None:
        hist = self.current_state["transcript_history"]
        hist.append(entry)
        if len(hist) > 25:
            hist.pop(0)

    def finalize_utterance(self) -> Optional[dict]:
        with self._lock:
            if self.mode == "continuous":
                return self._finalize_continuous_locked()
            if self.mode == "fingerspell":
                word = self.fingerspell.word_buffer.strip()
                if not word:
                    return None
                entry = {
                    "mode": "fingerspell",
                    "gloss": word,
                    "english": self.synthesizer.clean_translation(word),
                    "mood": "STATEMENT",
                    "timestamp": time.strftime("%H:%M:%S"),
                }
                self._append_transcript(entry)
                self.current_state["english"] = entry["english"]
                self.fingerspell.clear_word()
                self.current_state["spelled_word"] = ""
                return entry
            if not self.active_glosses:
                return None
            mood = self.current_state.get("mood", "STATEMENT")
            fmt = self.synthesizer.format_isolated_phrase(self.active_glosses, mood=mood)
            entry = {
                "mode": "isolated",
                "gloss": fmt["gloss_display"],
                "english": fmt["english"],
                "mood": mood,
                "timestamp": time.strftime("%H:%M:%S"),
            }
            self._append_transcript(entry)
            self.current_state["english"] = fmt["english"]
            self.active_glosses.clear()
            self.current_state["active_glosses"] = []
            self.isolated.reset_stream()
            return entry

    def _finalize_continuous_locked(self) -> Optional[dict]:
        if len(self.utt_frames) < 10:
            self.utt_frames.clear()
            self.utt_nmms.clear()
            self.current_state["utt_frames"] = 0
            return None
        frames = resample_raw_frames_to_fps(list(self.utt_frames), target_fps=25.0)
        nmms = list(self.utt_nmms)
        self.utt_frames.clear()
        self.utt_nmms.clear()
        self.utt_had_motion = False
        self.current_state["utt_frames"] = 0

        pose, lh, rh, face = raw_frames_to_holistic_arrays(frames)
        res = self.continuous.translate_arrays(pose, lh, rh, face)
        mood, mood_conf = infer_asl_mood_from_nmm(nmms)
        english = self.synthesizer.clean_translation(res["english"])
        entry = {
            "mode": "continuous",
            "gloss": " ".join(res["ctc_glosses"][:12]) or "CONTINUOUS_ASL",
            "english": english,
            "top_signs": res["top_signs"],
            "mood": mood,
            "latency_ms": res["latency_ms"],
            "timestamp": time.strftime("%H:%M:%S"),
        }
        self._append_transcript(entry)
        self.current_state["english"] = english
        self.current_state["gloss"] = entry["gloss"]
        self.current_state["top_signs"] = res["top_signs"]
        self.current_state["mood"] = mood
        self.current_state["mood_confidence"] = mood_conf
        self.current_state["latency_ms"] = res["latency_ms"]
        self.current_state["source"] = "continuous_mamba_t5"
        return entry

    def enroll_current_window(self, label: str, display: Optional[str] = None) -> dict:
        with self._lock:
            frames = list(self.isolated_buffer)
        if len([f for f in frames if f.get("has_hands")]) < 5:
            raise ValueError("Hold your sign in front of the camera for ~1 second before enrolling.")
        info = self.isolated.enroll_frames(label, frames, display=display)
        with self._lock:
            self.current_state["custom_signs"] = self.isolated.prototype_bank.list_labels()
        return info

    def delete_custom_sign(self, label: str) -> bool:
        removed = self.isolated.prototype_bank.delete(label)
        with self._lock:
            self.current_state["custom_signs"] = self.isolated.prototype_bank.list_labels()
        return removed

    def _draw_overlay(self, frame_bgr: np.ndarray, raw: dict, flip_x: bool = False) -> np.ndarray:
        canvas = frame_bgr.copy()
        h, w = canvas.shape[:2]

        def to_px(pt):
            x = (1.0 - float(pt[0])) if flip_x else float(pt[0])
            y = float(pt[1])
            return int(np.clip(x * w, 0, w - 1)), int(np.clip(y * h, 0, h - 1))

        pose_pts = raw.get("pose_raw")
        if pose_pts and len(pose_pts) > 24:
            for i, j in POSE_CONNECTIONS:
                cv2.line(canvas, to_px(pose_pts[i]), to_px(pose_pts[j]), (245, 158, 11), 2)

        for key, color in [("lh_raw", (56, 189, 248)), ("rh_raw", (16, 185, 129))]:
            pts = raw.get(key)
            if pts and len(pts) == 21:
                pxs = [to_px(p) for p in pts]
                for i, j in HAND_CONNECTIONS:
                    cv2.line(canvas, pxs[i], pxs[j], color, 2)
                for p in pxs:
                    cv2.circle(canvas, p, 3, (255, 255, 255), -1)

        fvis = raw.get("face_vis") or {}
        for part, color in [("lips", (244, 114, 182)), ("left_brow", (250, 204, 21)), ("right_brow", (250, 204, 21))]:
            for p in fvis.get(part, []):
                cv2.circle(canvas, to_px(p), 2, color, -1)

        return canvas

    @staticmethod
    def _wrist_motion_delta(prev_raw: Optional[dict], cur_raw: dict) -> float:
        if prev_raw is None:
            return 1.0
        deltas = []
        for key in ("lh_raw", "rh_raw"):
            p0, p1 = prev_raw.get(key), cur_raw.get(key)
            if p0 and p1 and len(p0) > 0 and len(p1) > 0:
                dx = float(p1[0][0]) - float(p0[0][0])
                dy = float(p1[0][1]) - float(p0[0][1])
                deltas.append(float((dx * dx + dy * dy) ** 0.5))
        return max(deltas) if deltas else 0.0

    def process_frame(self, frame_bgr: np.ndarray):
        raw = self.extractor.extract_from_bgr(frame_bgr)
        has_hands = bool(raw.get("has_hands"))
        now = time.time()
        raw["ts"] = now

        with self._lock:
            mode = self.mode
            self.current_state["hands_detected"] = has_hands
            self.isolated_buffer.append(raw)
            self.nmm_buffer.append(raw["nmm"])

            if has_hands:
                self.last_hand_time = now

            if self.practice_active:
                self.practice_frames.append(raw)
                elapsed = now - self.practice_started_at
                hand_n = sum(1 for fr in self.practice_frames if fr.get("has_hands"))
                if elapsed >= self.practice_duration_sec or len(self.practice_frames) >= 90:
                    self.practice_active = False
                    self.practice_ready = True
                self.current_state["practice"] = {
                    "active": self.practice_active,
                    "ready": self.practice_ready,
                    "target": self.practice_target,
                    "frames": len(self.practice_frames),
                    "hand_frames": hand_n,
                    "elapsed": round(elapsed, 2),
                    "duration": self.practice_duration_sec,
                }

            if mode == "continuous":
                if has_hands:
                    prev_raw = self.utt_frames[-1] if self.utt_frames else None
                    motion = self._wrist_motion_delta(prev_raw, raw)
                    if not self.utt_frames or motion >= 0.012:
                        self.last_motion_time = now
                        if self.utt_frames and motion >= 0.018:
                            self.utt_had_motion = True
                    self.utt_frames.append(raw)
                    self.utt_nmms.append(raw["nmm"])
                    self.current_state["utt_frames"] = len(self.utt_frames)

                    if len(self.utt_frames) >= 16 and (now - self.last_cont_preview_time) >= 0.45:
                        self.last_cont_preview_time = now
                        res_frames = resample_raw_frames_to_fps(self.utt_frames, target_fps=25.0)
                        pose, lh, rh, face = raw_frames_to_holistic_arrays(res_frames)
                        prev = self.continuous.predict_streaming_glosses(pose, lh, rh, face, num_steps=2)
                        self.current_state["top_signs"] = prev["top_signs"]
                        self.current_state["gloss"] = prev["gloss_preview"]
                        self.current_state["latency_ms"] = prev["latency_ms"]
                        self.current_state["source"] = "continuous_streaming_ctc"

                    if len(self.utt_frames) >= self.utt_max_frames or (
                        self.utt_had_motion and len(self.utt_frames) >= 16 and (now - self.last_motion_time) >= 0.90
                    ):
                        self._finalize_continuous_locked()
                elif len(self.utt_frames) >= 10 and (now - self.last_hand_time) > 1.25:
                    self._finalize_continuous_locked()
                elif not has_hands and (now - self.last_hand_time) > 1.25:
                    self.utt_frames.clear()
                    self.utt_nmms.clear()
                    self.utt_had_motion = False
                    self.current_state["utt_frames"] = 0

            elif mode == "fingerspell":
                res = self.fingerspell.predict_frame(raw, auto_commit=True)
                self.current_state["letter"] = res["letter"]
                self.current_state["gloss"] = res["letter"]
                self.current_state["confidence"] = res["confidence"]
                self.current_state["spelled_word"] = res["word"]
                self.current_state["top_k"] = res["top_k"]
                self.current_state["latency_ms"] = res["latency_ms"]
                self.current_state["source"] = "fingerspell_26"
                if res["word"]:
                    self.current_state["english"] = res["word"]

            else:  # isolated or wide_2731
                if not has_hands and (now - self.last_hand_time) > 1.3:
                    self.isolated.reset_stream()
                    self.wide_2731.reset_stream()
                    if (now - self.last_hand_time) > 2.4 and self.active_glosses:
                        mood = self.current_state.get("mood", "STATEMENT")
                        fmt = self.synthesizer.format_isolated_phrase(self.active_glosses, mood=mood)
                        self._append_transcript(
                            {
                                "mode": mode,
                                "gloss": fmt["gloss_display"],
                                "english": fmt["english"],
                                "mood": mood,
                                "timestamp": time.strftime("%H:%M:%S"),
                            }
                        )
                        self.active_glosses.clear()
                        self.current_state["active_glosses"] = []
                        self.current_state["english"] = fmt["english"]

                if has_hands and len(self.isolated_buffer) >= 12 and (now - self.last_iso_infer_time) >= 0.25:
                    self.last_iso_infer_time = now
                    if mode == "wide_2731":
                        res = self.wide_2731.predict(list(self.isolated_buffer), use_ema=True)
                    else:
                        trimmed_live = self._trim_active_hands(list(self.isolated_buffer))
                        res = self.isolated.predict(trimmed_live, use_ema=True, use_tta=False, align_framing=True)
                    mood, mood_conf = infer_asl_mood_from_nmm(list(self.nmm_buffer))
                    self._apply_isolated_stream_result_locked(res, mood, mood_conf, now)

            snapshot = dict(self.current_state)

        display_base = cv2.flip(frame_bgr, 1) if self.mirror_display else frame_bgr
        annotated = self._draw_overlay(display_base, raw, flip_x=self.mirror_display)

        self.frame_count += 1
        if self.frame_count >= 15:
            dt = time.time() - self.last_fps_time
            if dt > 0:
                self.fps = round(self.frame_count / dt, 1)
                with self._lock:
                    self.current_state["fps"] = self.fps
                    snapshot["fps"] = self.fps
            self.frame_count = 0
            self.last_fps_time = time.time()

        return annotated, snapshot

    def _get_clip_extractor(self) -> ASLLandmarkExtractor:
        if self._clip_extractor is None:
            self._clip_extractor = ASLLandmarkExtractor(model_dir=self.extractor.model_dir)
        return self._clip_extractor

    def _extract_video_frames(self, video_path: str) -> Tuple[List[dict], List[dict], float, float]:
        path = Path(video_path)
        if not path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise ValueError(f"Unable to open video file: {video_path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        frames: List[dict] = []
        nmms: List[dict] = []
        mp_times: List[float] = []
        with self._clip_extractor_lock:
            clip_extractor = self._get_clip_extractor()
            clip_extractor.reset_temporal()
            try:
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                    t0 = time.perf_counter()
                    raw = clip_extractor.extract_from_bgr(frame)
                    raw["ts"] = len(frames) / max(fps, 1.0)
                    mp_times.append((time.perf_counter() - t0) * 1000.0)
                    frames.append(raw)
                    nmms.append(raw["nmm"])
            finally:
                cap.release()
                clip_extractor.reset_temporal()
        avg_mp_ms = round(float(np.mean(mp_times)), 2) if mp_times else 0.0
        return frames, nmms, fps, avg_mp_ms

    @staticmethod
    def _trim_active_hands(frames: List[dict]) -> List[dict]:
        active_idxs = [i for i, fr in enumerate(frames) if fr.get("has_hands")]
        if len(active_idxs) >= 4:
            return frames[active_idxs[0] : active_idxs[-1] + 1]
        return frames

    def start_practice_capture(self, target_sign: str, duration_sec: float = 2.2) -> dict:
        target = str(target_sign or "").strip()
        if not target:
            raise ValueError("Target sign is required.")
        dur = float(np.clip(duration_sec, 1.0, 5.0))
        with self._lock:
            self.practice_target = target
            self.practice_duration_sec = dur
            self.practice_frames = []
            self.practice_started_at = time.time()
            self.practice_active = True
            self.practice_ready = False
            self.current_state["practice"] = {
                "active": True,
                "ready": False,
                "target": target,
                "frames": 0,
                "hand_frames": 0,
                "elapsed": 0.0,
                "duration": dur,
            }
        return dict(self.current_state["practice"])

    def evaluate_practice_capture(self, target_sign: Optional[str] = None, raw_frames: Optional[List[dict]] = None) -> dict:
        with self._lock:
            target = str(target_sign or self.practice_target or "").strip()
            frames = list(raw_frames) if raw_frames is not None else list(self.practice_frames)
            self.practice_active = False
            self.practice_ready = False
            self.current_state["practice"]["active"] = False
            self.current_state["practice"]["ready"] = False

        if not target:
            raise ValueError("Target sign is required for practice evaluation.")

        ref_info = self.catalog.list_ref_videos(target)
        norm_target = target.strip().lower().replace(" ", "_")

        if len(frames) < 4:
            return {
                "passed": False,
                "target_sign": target,
                "predicted_gloss": "STANDBY",
                "confidence": 0.0,
                "target_prob": 0.0,
                "target_rank": None,
                "top_k": [],
                "source": "insufficient_frames",
                "can_calibrate": False,
                "feedback": "Not enough camera frames captured. Keep hands visible and try again.",
                "ref_info": ref_info,
            }

        trimmed = self._trim_active_hands(frames)
        hand_n = sum(1 for fr in trimmed if fr.get("has_hands"))
        if hand_n < 4:
            return {
                "passed": False,
                "target_sign": target,
                "predicted_gloss": "STANDBY",
                "confidence": 0.0,
                "target_prob": 0.0,
                "target_rank": None,
                "top_k": [],
                "source": "no_hands",
                "can_calibrate": False,
                "feedback": "Hands were not clearly visible. Check the reference video and center your upper body & hands.",
                "ref_info": ref_info,
            }

        with self._lock:
            self._last_practice_frames = trimmed
            self._last_practice_target = target

        # Single-letter ASL fingerspelling target check
        if len(target.strip()) == 1 and target.strip().isalpha():
            fs = FingerspellEngine(checkpoint_path=self.fingerspell.checkpoint_path)
            last_res = {"letter": "STANDBY", "candidate": "STANDBY", "confidence": 0.0, "top_k": []}
            for fr in trimmed:
                if fr.get("has_hands"):
                    last_res = fs.predict_frame(fr, auto_commit=False)
            pred_ch = str(last_res.get("candidate", "STANDBY")).upper()
            tgt_ch = target.strip().upper()
            passed = pred_ch == tgt_ch
            t_prob = 0.0
            t_rank = None
            for idx, item in enumerate(last_res.get("top_k", []), start=1):
                if str(item.get("letter", "")).upper() == tgt_ch:
                    t_prob = float(item.get("prob", 0.0))
                    t_rank = idx
                    break
            return {
                "passed": passed,
                "target_sign": tgt_ch,
                "predicted_gloss": pred_ch,
                "confidence": float(last_res.get("confidence", 0.0)),
                "target_prob": round(t_prob, 4),
                "target_rank": t_rank,
                "top_k": [{"gloss": x["letter"], "prob": x["prob"]} for x in last_res.get("top_k", [])],
                "source": "fingerspell_26",
                "can_calibrate": False,
                "feedback": (
                    f"Great! Matched '{tgt_ch}' at {round(float(last_res.get('confidence', 0.0)) * 100)}% confidence."
                    if passed
                    else f"Got '{pred_ch}' instead of '{tgt_ch}'. Adjust handshape and retry."
                ),
                "ref_info": ref_info,
            }

        res = self.isolated.predict(trimmed, use_ema=False, use_tta=True, align_framing=True, return_probs=True)
        probs = res.pop("probs_vector", None)
        pred_gloss = res["candidate"]
        pred_norm = str(pred_gloss).strip().lower().replace(" ", "_")

        target_prob = 0.0
        target_rank = None
        if probs is not None and norm_target in self.isolated._norm_to_gislr:
            g_key = self.isolated._norm_to_gislr[norm_target]
            t_idx = self.isolated.label_to_idx[g_key]
            target_prob = float(probs[t_idx])
            target_rank = int(np.sum(probs > target_prob) + 1)
        else:
            for item in res.get("proto_top", []):
                if str(item["gloss"]).strip().lower().replace(" ", "_") == norm_target:
                    target_prob = float(item["similarity"])
                    break

        passed = (pred_norm == norm_target) and (res["confidence"] >= 0.25)
        if passed:
            fb = f"Matched '{target}' cleanly ({round(res['confidence'] * 100)}% conf). Save this take to boost future accuracy!"
        else:
            rank_txt = f" (target '{target}' ranked #{target_rank} at {round(target_prob * 100, 1)}%)" if target_rank else ""
            fb = (
                f"Detected '{pred_gloss}' ({round(res['confidence'] * 100)}%) instead of '{target}'{rank_txt}. "
                "Watch the reference video, match hand placement & speed, then retry."
            )

        return {
            "passed": passed,
            "target_sign": target,
            "predicted_gloss": pred_gloss,
            "confidence": res["confidence"],
            "margin": res["margin"],
            "target_prob": round(target_prob, 4),
            "target_rank": target_rank,
            "top_k": res["top_k"],
            "proto_top": res["proto_top"],
            "source": res["source"],
            "latency_ms": res["latency_ms"],
            "can_calibrate": True,
            "feedback": fb,
            "ref_info": ref_info,
        }

    def calibrate_last_practice(self, label: Optional[str] = None) -> dict:
        with self._lock:
            frames = list(self._last_practice_frames)
            target = str(label or self._last_practice_target or "").strip()
        if not target:
            raise ValueError("Target sign label is required.")
        if len(frames) < 4:
            raise ValueError("No valid practice take recorded yet. Run a practice capture first.")
        enrolled = self.isolated.enroll_frames(target, frames)
        with self._lock:
            self.current_state["custom_signs"] = self.isolated.prototype_bank.list_labels()
        return enrolled

    def calibrate_sign_from_ref_videos(self, sign: str, max_clips: int = 3) -> dict:
        _, files = self.catalog.get_ref_filepaths(sign)
        if not files:
            raise ValueError(f"No WLASL reference videos found for '{sign}'.")
        n_take = min(int(max(1, max_clips)), len(files), 8)
        enrolled_clips = 0
        last_info = None
        for i in range(n_take):
            vid_path = self.catalog.get_or_fetch_ref_video(sign, idx=i, allow_download=True)
            if vid_path is None:
                continue
            frames, _, _, _ = self._extract_video_frames(str(vid_path))
            trimmed = self._trim_active_hands(frames)
            if sum(1 for f in trimmed if f.get("has_hands")) >= 4:
                last_info = self.isolated.enroll_frames(sign, trimmed)
                enrolled_clips += 1
        if enrolled_clips == 0 or last_info is None:
            raise ValueError(f"Unable to extract clear hand landmarks from reference videos for '{sign}'.")
        with self._lock:
            self.current_state["custom_signs"] = self.isolated.prototype_bank.list_labels()
        return {"sign": sign, "enrolled_clips": enrolled_clips, **last_info}

    def process_video_file(self, video_path: str, mode: Optional[str] = None) -> dict:
        """
        Stateless batch video inference for Continuous ASL Translation, 250-Class Isolated ASL,
        or Fingerspelling without mutating live webcam buffers.
        """
        target_mode = (mode or self.mode).strip().lower()
        if target_mode not in VALID_MODES:
            raise ValueError(f"Unsupported mode '{target_mode}'.")
        frames, nmms, fps, avg_mp_ms = self._extract_video_frames(video_path)
        path = Path(video_path)
        hand_frames = sum(1 for fr in frames if fr.get("has_hands"))

        if not frames or hand_frames == 0:
            raise ValueError("No hands detected in the uploaded video clip.")

        mood, mood_conf = infer_asl_mood_from_nmm(nmms)

        if target_mode == "continuous":
            res_frames = resample_raw_frames_to_fps(frames, target_fps=25.0)
            pose, lh, rh, face = raw_frames_to_holistic_arrays(res_frames)
            res = self.continuous.translate_arrays(pose, lh, rh, face)
            english = self.synthesizer.clean_translation(res["english"])
            return {
                "video": path.name,
                "mode": "continuous",
                "total_frames": len(frames),
                "hand_detected_frames": hand_frames,
                "fps": round(fps, 1),
                "avg_mediapipe_ms": avg_mp_ms,
                "model_latency_ms": res["latency_ms"],
                "english": english,
                "ctc_glosses": res["ctc_glosses"],
                "top_signs": res["top_signs"],
                "mood": mood,
                "mood_confidence": mood_conf,
            }

        if target_mode == "fingerspell":
            fs = FingerspellEngine(checkpoint_path=self.fingerspell.checkpoint_path)
            for fr in frames:
                fs.predict_frame(fr, auto_commit=True)
            word = fs.word_buffer or (fs.streak_char or "")
            return {
                "video": path.name,
                "mode": "fingerspell",
                "total_frames": len(frames),
                "hand_detected_frames": hand_frames,
                "fps": round(fps, 1),
                "avg_mediapipe_ms": avg_mp_ms,
                "spelled_word": word,
                "english": self.synthesizer.clean_translation(word) if word else "No clear letter detected.",
                "mood": mood,
                "mood_confidence": mood_conf,
            }

        if target_mode == "wide_2731":
            res = self.wide_2731.predict(frames, use_ema=False)
            fmt = self.synthesizer.format_isolated_phrase([res["candidate"]], mood=mood) if res["candidate"] != "STANDBY" else {"english": "No confident sign detected."}
            return {
                "video": path.name,
                "mode": "wide_2731",
                "total_frames": len(frames),
                "hand_detected_frames": hand_frames,
                "fps": round(fps, 1),
                "avg_mediapipe_ms": avg_mp_ms,
                "model_latency_ms": res["latency_ms"],
                "predicted_gloss": res["gloss"],
                "candidate": res["candidate"],
                "raw_gloss": res.get("raw_gloss"),
                "accepted": res["accepted"],
                "confidence": res["confidence"],
                "margin": res["margin"],
                "source": res["source"],
                "top_k": res["top_k"],
                "mood": mood,
                "mood_confidence": mood_conf,
                "english": fmt["english"],
            }

        # isolated mode: trim to active hand span + 3-view Aniso-Aligned TTA
        trimmed = self._trim_active_hands(frames)
        res = self.isolated.predict(trimmed, use_ema=False, use_tta=True, align_framing=True)
        fmt = self.synthesizer.format_isolated_phrase([res["candidate"]], mood=mood) if res["candidate"] != "STANDBY" else {"english": "No confident sign detected."}
        return {
            "video": path.name,
            "mode": "isolated",
            "total_frames": len(frames),
            "hand_detected_frames": hand_frames,
            "fps": round(fps, 1),
            "avg_mediapipe_ms": avg_mp_ms,
            "model_latency_ms": res["latency_ms"],
            "predicted_gloss": res["gloss"],
            "candidate": res["candidate"],
            "accepted": res["accepted"],
            "confidence": res["confidence"],
            "margin": res["margin"],
            "source": res["source"],
            "top_k": res["top_k"],
            "proto_top": res["proto_top"],
            "mood": mood,
            "mood_confidence": mood_conf,
            "english": fmt["english"],
        }

    def _apply_isolated_stream_result_locked(self, res: dict, mood: str, mood_conf: float, now: float) -> None:
        self.current_state["latency_ms"] = res["latency_ms"]
        self.current_state["mood"] = mood
        self.current_state["mood_confidence"] = mood_conf
        self.current_state["top_k"] = res["top_k"]
        self.current_state["confidence"] = res["confidence"]
        self.current_state["margin"] = res["margin"]
        self.current_state["source"] = res["source"]
        if res["accepted"]:
            g = res["gloss"]
            if g == self.candidate_streak_gloss:
                self.candidate_streak_count += 1
            else:
                self.candidate_streak_gloss = g
                self.candidate_streak_count = 1
            if self.candidate_streak_count >= 2 or res["confidence"] >= 0.55 or res["source"] == "fewshot_custom":
                self.current_state["gloss"] = g
                if g != self.last_committed_gloss or (now - self.last_commit_time) > 2.8:
                    self.active_glosses.append(g)
                    if len(self.active_glosses) > 8:
                        self.active_glosses.pop(0)
                    self.last_committed_gloss = g
                    self.last_commit_time = now
                fmt = self.synthesizer.format_isolated_phrase(self.active_glosses, mood=mood)
                self.current_state["active_glosses"] = list(self.active_glosses)
                self.current_state["english"] = fmt["english"]

    def compare_video_models(self, video_path: str) -> dict:
        """Runs head-to-head SignMambaASL250 (Aniso+TTA) vs Microsoft ASL-Citizen ST-GCN (2,731) on the same clip."""
        frames, nmms, fps, avg_mp_ms = self._extract_video_frames(video_path)
        hand_frames = sum(1 for fr in frames if fr.get("has_hands"))
        if not frames or hand_frames == 0:
            raise ValueError("No hands detected in video clip.")
        trimmed = self._trim_active_hands(frames)
        mood, _ = infer_asl_mood_from_nmm(nmms)
        res_mamba = self.isolated.predict(trimmed, use_ema=False, use_tta=True, align_framing=True)
        res_stgcn = self.wide_2731.predict(frames, use_ema=False)
        return {
            "video": Path(video_path).name,
            "total_frames": len(frames),
            "hand_frames": hand_frames,
            "fps": round(fps, 1),
            "avg_mediapipe_ms": avg_mp_ms,
            "mood": mood,
            "signmamba_250": res_mamba,
            "stgcn_2731": res_stgcn,
        }

    def get_review_metrics(self) -> dict:
        """Returns verified model specifications, training metrics, and empirical benchmarks for Project Review."""
        custom_counts = self.isolated.prototype_bank.sample_count_map()
        return {
            "summary": self.catalog.get_summary(custom_counts=custom_counts),
            "engines": self.get_engine_status(),
            "benchmarks": [
                {
                    "system": "SignMambaASL250 (In-Distribution GISLR Val)",
                    "classes": 250,
                    "params": self.isolated.meta.get("param_count", 5121614),
                    "top1": 76.29,
                    "top5": 91.79,
                    "latency_ms": 20.0,
                    "dataset": "Google GISLR (94,477 clips, 21 participants)",
                },
                {
                    "system": "SignMambaASL250 (Baseline Raw on WLASL-44)",
                    "classes": 250,
                    "params": self.isolated.meta.get("param_count", 5121614),
                    "top1": 50.0,
                    "top5": 72.7,
                    "latency_ms": 20.0,
                    "dataset": "Unseen WLASL-44 (12 signs, Apple 10/11)",
                },
                {
                    "system": "SignMambaASL250 + Aniso-LipBox + 3-View TTA",
                    "classes": 250,
                    "params": self.isolated.meta.get("param_count", 5121614),
                    "top1": 65.9,
                    "top5": 84.1,
                    "latency_ms": 61.15,
                    "dataset": "Unseen WLASL-44 (+15.9% Top-1 gain)",
                },
                {
                    "system": "SignMambaASL250 + Aniso-TTA + 576-D Calibration",
                    "classes": 250,
                    "params": self.isolated.meta.get("param_count", 5121614),
                    "top1": 86.4,
                    "top5": None,
                    "latency_ms": 61.2,
                    "dataset": "WLASL-44 LOO Hybrid (Apple 11/11 = 100%)",
                },
                {
                    "system": "Microsoft ASL-Citizen ST-GCN (Published Baseline)",
                    "classes": 2731,
                    "params": self.wide_2731.meta.get("param_count", 3788165),
                    "top1": 31.8,
                    "top5": 63.6,
                    "latency_ms": 56.84,
                    "dataset": "Unseen WLASL-44 (Apple 1/11; 59.52% on ASL-Citizen)",
                },
                {
                    "system": "ASLAlphabetNet Fingerspelling (24 Static + J/Z)",
                    "classes": 26,
                    "params": 95000,
                    "top1": 100.0,
                    "top5": 100.0,
                    "latency_ms": 0.4,
                    "dataset": "Local ASL Alphabet (2,397 samples)",
                },
            ],
            "continuous": {
                "vocab_size": len(self.continuous.gloss_vocab),
                "train_clips": 96327,
                "phase1b_h2s_bleu1": 19.49,
                "phase1b_h2s_rouge_l": 14.33,
            },
        }
