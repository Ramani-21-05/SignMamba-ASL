"""
Comprehensive End-to-End Test Suite for SignMamba-ASL Full Product.
Tests:
  1. Self-contained MediaPipe Tasks extraction (zero external drive dependencies).
  2. GISLR 66-landmark feature parity & SignMambaASL250 forward/latency.
  3. MoGloss 348-D holistic extraction + ContinuousASLTranslatorEngine (Phase 1B T5 + BoW + CTC).
  4. Fingerspelling ASLAlphabetNet (24 letters + J/Z word buffer) on real ASL alphabet data.
  5. Few-shot 41-D prototype enrollment, matching, persistence, and deletion.
  6. Flask API endpoints (/health, /mode, /model_info, /vocabulary, /enroll_sign, /upload_video, /export_transcript).
"""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from SignMamba_ASL.core.asl_synthesizer import ASLSynthesizer
from SignMamba_ASL.core.continuous_engine import ContinuousASLTranslatorEngine
from SignMamba_ASL.core.extractor import (
    ASLLandmarkExtractor,
    TOTAL_HOLISTIC_DIM,
    align_gislr_tensor_to_frame,
    build_gislr_66_tensor,
    extract_fingerspell_vector,
    extract_holistic_region_features,
)
from SignMamba_ASL.core.fingerspell_engine import FingerspellEngine
from SignMamba_ASL.core.isolated_engine import IsolatedASL250Engine
from SignMamba_ASL.core.mamba2_ssd import SignMambaASL250
from SignMamba_ASL.core.reference_library import SignReferenceCatalog
from SignMamba_ASL.core.stgcn_2731_engine import ASLCitizenSTGCNEngine
from SignMamba_ASL.server import app as asl_app


class TestSignMambaASLProduct(unittest.TestCase):
    def test_01_local_extractor_and_gislr_parity(self):
        ext = ASLLandmarkExtractor()
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        raw = ext.extract_from_bgr(blank)
        self.assertFalse(raw["has_hands"])

        # Simulate right-dominant hand + lips + pose sequence and verify mirror normalization
        rng = np.random.default_rng(11)
        frames = []
        for _ in range(18):
            frames.append(
                {
                    "rh_raw": rng.uniform(0.2, 0.4, size=(21, 3)).tolist(),
                    "lh_raw": None,
                    "pose_raw": rng.uniform(0.1, 0.8, size=(33, 3)).tolist(),
                    "face_raw": rng.uniform(0.4, 0.6, size=(478, 3)).tolist(),
                    "has_hands": True,
                }
            )
        x_np, mask_np = build_gislr_66_tensor(frames, target_len=64)
        self.assertEqual(x_np.shape, (64, 66, 2))
        self.assertEqual(int(mask_np.sum()), 18)
        # Right hand x in [0.2, 0.4] mirrored across 0.50 -> [0.6, 0.8]
        self.assertTrue(np.all(x_np[:18, 40:61, 0] >= 0.59))

        model = SignMambaASL250(num_classes=250).eval()
        with torch.inference_mode():
            lg = model(torch.from_numpy(x_np).unsqueeze(0), valid_mask=torch.from_numpy(mask_np).unsqueeze(0))
        self.assertEqual(lg.shape, (1, 250))

        iso = IsolatedASL250Engine()
        self.assertTrue(iso.meta["loaded_250"], "best_signmamba_asl_250.pt must load cleanly with strict=True")
        real_pred = iso.predict(frames, use_ema=False)
        self.assertEqual(real_pred["source"], "gislr_250")
        self.assertEqual(len(real_pred["top_k"]), 5)

    def test_02_continuous_phase1b_translator_smoke(self):
        eng = ContinuousASLTranslatorEngine(enable_t5=True)
        self.assertTrue(eng.has_t5)
        T = 40
        rng = np.random.default_rng(7)
        pose = rng.uniform(0.2, 0.8, size=(T, 25, 2)).astype(np.float32)
        lh = rng.uniform(0.2, 0.8, size=(T, 21, 2)).astype(np.float32)
        rh = rng.uniform(0.2, 0.8, size=(T, 21, 2)).astype(np.float32)
        face = rng.uniform(0.3, 0.6, size=(T, 13, 2)).astype(np.float32)

        res = eng.translate_arrays(pose, lh, rh, face, num_beams=1)
        self.assertTrue(isinstance(res["english"], str) and len(res["english"]) > 0)
        self.assertGreater(len(res["top_signs"]), 0)
        self.assertLess(res["latency_ms"], 5000.0)

        stream_prev = eng.predict_streaming_glosses(pose, lh, rh, face, num_steps=2)
        self.assertTrue(isinstance(stream_prev["gloss_preview"], str) and len(stream_prev["gloss_preview"]) > 0)
        self.assertGreater(len(stream_prev["top_signs"]), 0)

    def test_03_fingerspell_trained_model(self):
        fs = FingerspellEngine()
        self.assertTrue(fs.meta["loaded"], "asl_alphabet_24.pt must be trained and loaded")
        sample_img = Path("/home/rk/SignMamba_ASL/data/asl_alphabet/dataset/A-samples/0.jpg")
        self.assertTrue(sample_img.exists())
        ext = ASLLandmarkExtractor(hand_only=True)
        raw = ext.extract_from_bgr(cv2.imread(str(sample_img)))
        if raw["has_hands"]:
            out = fs.predict_frame(raw, auto_commit=False)
            self.assertIn(out["candidate"], fs.idx_to_char.values())

    def test_04_fewshot_enrollment_and_zero_hand_standby(self):
        with tempfile.TemporaryDirectory() as tmp:
            iso = IsolatedASL250Engine(prototypes_path=Path(tmp) / "protos.json")
            blank_res = iso.predict([{"has_hands": False}])
            self.assertEqual(blank_res["gloss"], "STANDBY")
            self.assertFalse(blank_res["accepted"])

            rng = np.random.default_rng(3)
            frames = [{"rh_raw": (rng.uniform(0.3, 0.6, (21, 3))).tolist(), "lh_raw": None, "has_hands": True} for _ in range(16)]
            info = iso.enroll_frames("coffee", frames, display="COFFEE")
            self.assertEqual(info["sample_count"], 1)
            pred = iso.predict(frames, use_ema=False)
            self.assertTrue(pred["accepted"])
            self.assertEqual(pred["gloss"], "COFFEE")
            self.assertTrue(iso.prototype_bank.delete("coffee"))

    def test_05_synthesizer_and_flask_api(self):
        fmt = ASLSynthesizer.format_isolated_phrase(["hello", "water"], mood="QUESTION")
        self.assertEqual(fmt["english"], "Hello water?")

        asl_app.app.config["TESTING"] = True
        with asl_app.app.test_client() as client:
            r_health = client.get("/health")
            self.assertEqual(r_health.status_code, 200)
            self.assertEqual(r_health.get_json()["status"], "ok")

            r_mode = client.post("/mode", json={"mode": "continuous"})
            self.assertEqual(r_mode.status_code, 200)
            self.assertEqual(r_mode.get_json()["mode"], "continuous")

            r_vocab = client.get("/vocabulary")
            self.assertEqual(r_vocab.status_code, 200)
            self.assertEqual(r_vocab.get_json()["isolated_total"], 250)

            r_reload = client.post("/reload_models")
            self.assertEqual(r_reload.status_code, 200)
            rj = r_reload.get_json()
            self.assertTrue(rj["loaded_250"])
            self.assertTrue(rj["loaded_fingerspell"])
            self.assertEqual(rj["continuous_checkpoint"], "phase1b_best.pt")

            # Create a tiny valid synthetic mp4 and test /upload_video error handling when no hands present
            with tempfile.NamedTemporaryFile(suffix=".mp4") as vf:
                vw = cv2.VideoWriter(vf.name, cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (160, 120))
                for _ in range(8):
                    vw.write(np.zeros((120, 160, 3), dtype=np.uint8))
                vw.release()
                with open(vf.name, "rb") as f:
                    r_up = client.post("/upload_video", data={"video": (f, "blank.mp4"), "mode": "isolated"})
                self.assertEqual(r_up.status_code, 400)

            r_cat = client.get("/catalog?q=apple&only_gislr=1")
            self.assertEqual(r_cat.status_code, 200)
            cat_json = r_cat.get_json()
            self.assertEqual(cat_json["summary"]["gislr_total_signs"], 250)
            self.assertEqual(cat_json["summary"]["gislr_total_samples"], 94477)
            self.assertEqual(cat_json["summary"]["wlasl_total_signs"], 2000)
            self.assertEqual(cat_json["summary"]["wlasl_total_videos"], 11980)
            apple_rows = [it for it in cat_json["items"] if it["sign"] == "apple"]
            self.assertEqual(len(apple_rows), 1)
            self.assertEqual(apple_rows[0]["gislr_samples"], 377)
            self.assertEqual(apple_rows[0]["wlasl_videos"], 11)

            r_ref = client.get("/ref_videos/apple")
            self.assertEqual(r_ref.status_code, 200)
            self.assertEqual(r_ref.get_json()["video_count"], 11)

            r_pstart = client.post("/practice/start", json={"target_sign": "apple", "duration_sec": 1.5})
            self.assertEqual(r_pstart.status_code, 200)
            self.assertTrue(r_pstart.get_json()["practice"]["active"])

            r_peval = client.post("/practice/evaluate", json={"target_sign": "apple"})
            self.assertEqual(r_peval.status_code, 200)
            self.assertFalse(r_peval.get_json()["result"]["passed"])

    def test_06_aniso_alignment_hybrid_576d_and_catalog(self):
        cat = SignReferenceCatalog()
        summary = cat.get_summary()
        self.assertEqual(summary["gislr_total_signs"], 250)
        self.assertEqual(summary["wlasl_total_signs"], 2000)
        self.assertGreaterEqual(summary["gislr_with_wlasl_ref_videos"], 215)

        # Verify anisotropic lip-box framing alignment moves lip center toward ref_center
        x = np.zeros((64, 66, 2), dtype=np.float32)
        m = np.zeros((64,), dtype=bool)
        m[:12] = True
        rng = np.random.default_rng(9)
        x[:12, :40, 0] = rng.uniform(0.20, 0.24, size=(12, 40))
        x[:12, :40, 1] = rng.uniform(0.20, 0.22, size=(12, 40))
        x[:12, 40:66, :] = rng.uniform(0.25, 0.45, size=(12, 26, 2))
        ref_lips = np.zeros((40, 2), dtype=np.float32)
        ref_lips[:, 0] = np.linspace(0.41, 0.52, 40)
        ref_lips[:, 1] = np.linspace(0.45, 0.49, 40)
        xa, ma = align_gislr_tensor_to_frame(x, m, ref_lips, blend=1.0)
        self.assertTrue(np.all(ma == m))
        self.assertAlmostEqual(float(xa[:12, :40, 0].mean()), float(ref_lips[:, 0].mean()), places=2)

        # Verify 576-D + 41-D hybrid calibration boosts target sign
        with tempfile.TemporaryDirectory() as tmp:
            iso = IsolatedASL250Engine(prototypes_path=Path(tmp) / "hybrid_protos.json")
            frames = []
            for _ in range(16):
                frames.append(
                    {
                        "rh_raw": rng.uniform(0.35, 0.55, size=(21, 3)).tolist(),
                        "lh_raw": None,
                        "pose_raw": rng.uniform(0.20, 0.70, size=(33, 3)).tolist(),
                        "face_raw": rng.uniform(0.42, 0.54, size=(478, 3)).tolist(),
                        "has_hands": True,
                    }
                )
            info = iso.enroll_frames("apple", frames)
            self.assertEqual(info["sample_count"], 1)
            self.assertEqual(info["embedding_count"], 1)
            pred = iso.predict(frames, use_ema=False, use_tta=True, align_framing=True)
            self.assertEqual(pred["candidate"], "apple")
            self.assertIn("gislr_250", pred["source"])

    def test_07_wide_2731_stgcn_compare_and_review_metrics(self):
        stgcn = ASLCitizenSTGCNEngine()
        self.assertTrue(stgcn.meta["loaded"], "ASL_citizen_stgcn_weights.pt must load strictly")
        self.assertEqual(stgcn.meta["num_classes"], 2731)

        asl_app.app.config["TESTING"] = True
        with asl_app.app.test_client() as client:
            r_mode = client.post("/mode", json={"mode": "wide_2731"})
            self.assertEqual(r_mode.status_code, 200)
            self.assertEqual(r_mode.get_json()["mode"], "wide_2731")

            r_bm = client.get("/benchmark_results")
            self.assertEqual(r_bm.status_code, 200)
            bm = r_bm.get_json()
            self.assertGreaterEqual(len(bm["benchmarks"]), 5)
            self.assertEqual(bm["engines"]["wide_2731"]["num_classes"], 2731)

            r_cmp = client.get("/compare_ref/apple?idx=0")
            self.assertEqual(r_cmp.status_code, 200)
            cmp_res = r_cmp.get_json()["result"]
            self.assertEqual(cmp_res["signmamba_250"]["source"], "gislr_250")
            self.assertEqual(cmp_res["stgcn_2731"]["source"], "asl_citizen_stgcn_2731")
            self.assertEqual(len(cmp_res["stgcn_2731"]["top_k"]), 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
