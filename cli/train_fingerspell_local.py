"""
Trains the 24-Letter ASL Fingerspelling Landmark Network (`ASLAlphabetNet`) locally
on `/home/rk/SignMamba_ASL/data/asl_alphabet` using MediaPipe HandLandmarker.
"""

import json
from pathlib import Path
import random
import sys
import time

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from SignMamba_ASL.core.extractor import DEFAULT_MODEL_DIR, extract_fingerspell_vector
from SignMamba_ASL.core.fingerspell_engine import ASLAlphabetNet, DEFAULT_FS_CKPT


def main():
    t0 = time.time()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    data_root = Path("/home/rk/SignMamba_ASL/data/asl_alphabet/dataset")
    hand_task = str(DEFAULT_MODEL_DIR / "hand_landmarker.task")
    detector = mp_vision.HandLandmarker.create_from_options(
        mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=hand_task),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=0.30,
        )
    )

    dirs = sorted([d for d in data_root.iterdir() if d.is_dir() and d.name.endswith("-samples")])
    chars = [d.name.split("-")[0] for d in dirs]
    char_map = {c: i for i, c in enumerate(chars)}

    X_list, y_list = [], []
    for c_idx, d in enumerate(dirs):
        imgs = sorted(d.glob("*.jpg"))
        random.shuffle(imgs)
        ok = 0
        for p in imgs[:120]:
            bgr = cv2.imread(str(p))
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if not res.hand_landmarks:
                continue
            pts = np.array([[lm.x, lm.y] for lm in res.hand_landmarks[0]], dtype=np.float32)
            cat = res.handedness[0][0].category_name if res.handedness else "Right"
            vec = extract_fingerspell_vector(pts, is_left=(cat == "Left"))
            X_list.append(vec)
            y_list.append(c_idx)
            ok += 1
        print(f"  [{chars[c_idx]}] extracted {ok} hand samples", flush=True)

    X = np.stack(X_list, axis=0)
    y = np.asarray(y_list, dtype=np.int64)
    perm = np.random.permutation(len(X))
    X, y = X[perm], y[perm]

    split = int(0.85 * len(X))
    X_tr, y_tr = torch.from_numpy(X[:split]), torch.from_numpy(y[:split])
    X_va, y_va = torch.from_numpy(X[split:]), torch.from_numpy(y[split:])

    model = ASLAlphabetNet(in_dim=104, num_classes=len(chars))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=64, shuffle=True)

    best_acc = 0.0
    best_state = None
    for ep in range(1, 51):
        model.train()
        for bx, by in loader:
            bx_aug = bx + torch.randn_like(bx) * 0.02
            opt.zero_grad()
            loss = F.cross_entropy(model(bx_aug), by, label_smoothing=0.05)
            loss.backward()
            opt.step()

        model.eval()
        with torch.inference_mode():
            acc = float((model(X_va).argmax(dim=-1) == y_va).float().mean().item() * 100.0)
        if acc >= best_acc:
            best_acc = acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    DEFAULT_FS_CKPT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arch": "ASLAlphabetNet",
            "in_dim": 104,
            "char_map": char_map,
            "val_acc": round(best_acc, 2),
            "samples": int(len(X)),
            "model_state_dict": best_state,
        },
        DEFAULT_FS_CKPT,
    )
    print(f"✓ Saved {DEFAULT_FS_CKPT} | {len(chars)} letters | {len(X)} samples | Val Acc={best_acc:.2f}% in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
