# SignMamba-ASL: Standalone American Sign Language Recognition & Translation Product

A self-contained, CPU-real-time ASL studio combining three specialized neural engines with zero external-drive dependencies:

1. **Continuous ASL-to-English Translation (`core/continuous_engine.py`)**
   - `RecursiveSignMambaTranslator`: 348-D Multi-Region Holistic Stems (Left Hand + Right Hand + Upper Pose + 13-pt Face) + Chunked Mamba-2 SSD + Depthwise Conv + RoPE Attention inside a K-step TRM-style recursive loop + T5 decoder + Semantic Sign-Bag (`bow_head`) + CTC gloss alignment.
2. **250-Sign Isolated ASL + Zero-GPU Few-Shot Enrollment (`core/isolated_engine.py`)**
   - `SignMambaASL250`: Trained on 94,477 Google GISLR clips (40 Lips + 21 Dominant Hand + 5 Arm Pose + Biomechanical Kinematics).
   - `CustomASLPrototypeBank`: Instant 41-D rotation/handedness-invariant few-shot sign enrollment in 1-3 camera takes.
3. **26-Letter ASL Fingerspelling (`core/fingerspell_engine.py`)**
   - `ASLAlphabetNet`: 104-D normalized 21-joint handshape landmark network (100% validation accuracy across 24 static letters) + fingertip trajectory detector for `J` and `Z`.

## Quick Start

```bash
/home/rk/SignMamba_ASL/run.sh
# Open http://localhost:5055
```

## Run Automated Tests

```bash
/home/rk/SignMamba_ASL/.venv/bin/python /home/rk/SignMamba_ASL/tests/test_asl_product.py
```

## CLI Video Analysis

```bash
/home/rk/SignMamba_ASL/.venv/bin/python /home/rk/SignMamba_ASL/cli/translate_video.py path/to/clip.mp4 --mode continuous
```
