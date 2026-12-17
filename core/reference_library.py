"""
Sign Catalog, Sample Counts & Reference Video Library for SignMamba-ASL.

Combines:
  - Google GISLR-250 per-sign training/validation clip counts (94,477 clips across 250 signs)
  - Voxel51/WLASL-2000 reference video index (11,980 real ASL .mp4 clips across 2,000 signs)
  - Local ASL Fingerspelling Alphabet dataset counts (24 static letters + J/Z dynamic)
  - Continuous MoGloss gloss vocabulary metadata (2,500 gloss tokens)
  - On-demand local .mp4 caching so any reference sign video plays offline/instantaneously.
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import urllib.request

PRODUCT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINTS_DIR = PRODUCT_ROOT / "checkpoints"
DEFAULT_GISLR_COUNTS = CHECKPOINTS_DIR / "gislr_250_sample_counts.json"
DEFAULT_GISLR_LABELS = CHECKPOINTS_DIR / "gislr_250_labels.json"
DEFAULT_WLASL_INDEX = CHECKPOINTS_DIR / "wlasl_video_index.json"
DEFAULT_GLOSS_VOCAB = CHECKPOINTS_DIR / "gloss_vocab_1b.json"
DEFAULT_ALPHA_DIR = PRODUCT_ROOT / "data" / "asl_alphabet" / "dataset"
DEFAULT_REF_CACHE_DIR = PRODUCT_ROOT / "data" / "ref_videos"
HF_WLASL_BASE = "https://huggingface.co/datasets/Voxel51/WLASL/resolve/main"

# Verified ASL semantic aliases mapping GISLR gloss tokens to WLASL reference glosses
GISLR_TO_WLASL_ALIAS: Dict[str, str] = {
    "callonphone": "telephone",
    "fireman": "firefighter",
    "glasswindow": "window",
    "grandpa": "grandfather",
    "into": "in",
    "jeans": "pants",
    "lips": "lip",
    "look": "look at",
    "minemy": "mine",
    "nuts": "nut",
    "puzzle": "puzzled",
    "shoe": "shoes",
    "wake": "wake up",
    "weus": "we",
}


class SignReferenceCatalog:
    """Manages total sign counts, per-sign sample statistics, and local/remote WLASL .mp4 reference videos."""

    def __init__(
        self,
        gislr_counts_path: Optional[Path] = None,
        wlasl_index_path: Optional[Path] = None,
        ref_cache_dir: Optional[Path] = None,
    ):
        self.gislr_counts_path = Path(gislr_counts_path) if gislr_counts_path else DEFAULT_GISLR_COUNTS
        self.wlasl_index_path = Path(wlasl_index_path) if wlasl_index_path else DEFAULT_WLASL_INDEX
        self.ref_cache_dir = Path(ref_cache_dir) if ref_cache_dir else DEFAULT_REF_CACHE_DIR
        self.ref_cache_dir.mkdir(parents=True, exist_ok=True)

        self.gislr_counts: Dict[str, int] = {}
        self.wlasl_index: Dict[str, List[str]] = {}
        self._wlasl_nospace: Dict[str, str] = {}
        self.alphabet_counts: Dict[str, int] = {}
        self.continuous_vocab_total = 0

        self._load_indexes()

    def _load_indexes(self) -> None:
        if self.gislr_counts_path.exists():
            self.gislr_counts = {str(k): int(v) for k, v in json.loads(self.gislr_counts_path.read_text()).items()}
        elif DEFAULT_GISLR_LABELS.exists():
            labels = json.loads(DEFAULT_GISLR_LABELS.read_text())
            self.gislr_counts = {str(k): 0 for k in labels}

        if self.wlasl_index_path.exists():
            self.wlasl_index = json.loads(self.wlasl_index_path.read_text())
            self._wlasl_nospace = {k.replace(" ", ""): k for k in self.wlasl_index}

        if DEFAULT_ALPHA_DIR.exists():
            for d in sorted(DEFAULT_ALPHA_DIR.iterdir()):
                if d.is_dir() and d.name.endswith("-samples"):
                    ch = d.name.split("-")[0]
                    self.alphabet_counts[ch] = len(list(d.glob("*.jpg")))

        if DEFAULT_GLOSS_VOCAB.exists():
            vocab = json.loads(DEFAULT_GLOSS_VOCAB.read_text())
            self.continuous_vocab_total = max(0, len(vocab) - 2)  # exclude <blank> and <unk>

    def resolve_wlasl_gloss(self, sign: str) -> Optional[str]:
        s = str(sign or "").strip().lower()
        if not s:
            return None
        if s in self.wlasl_index:
            return s
        s_sp = s.replace("_", " ")
        if s_sp in self.wlasl_index:
            return s_sp
        s_ns = s_sp.replace(" ", "")
        if s_ns in self._wlasl_nospace:
            return self._wlasl_nospace[s_ns]
        alias = GISLR_TO_WLASL_ALIAS.get(s_ns)
        if alias and alias in self.wlasl_index:
            return alias
        return None

    def get_ref_filepaths(self, sign: str) -> Tuple[Optional[str], List[str]]:
        w_gloss = self.resolve_wlasl_gloss(sign)
        if not w_gloss:
            return None, []
        return w_gloss, list(self.wlasl_index.get(w_gloss, []))

    def _local_ref_path(self, rel_filepath: str) -> Path:
        clean_rel = rel_filepath.lstrip("/")
        return self.ref_cache_dir / clean_rel

    def _hf_cached_path(self, rel_filepath: str) -> Optional[Path]:
        hf_root = Path.home() / ".cache" / "huggingface" / "hub" / "datasets--Voxel51--WLASL" / "snapshots"
        if not hf_root.exists():
            return None
        for snap in hf_root.iterdir():
            cand = snap / rel_filepath
            if cand.exists() and cand.stat().st_size > 0:
                return cand
        return None

    def is_cached(self, rel_filepath: str) -> bool:
        p = self._local_ref_path(rel_filepath)
        return (p.exists() and p.stat().st_size > 0) or (self._hf_cached_path(rel_filepath) is not None)

    def get_or_fetch_ref_video(self, sign: str, idx: int = 0, allow_download: bool = True) -> Optional[Path]:
        _, files = self.get_ref_filepaths(sign)
        if not files:
            return None
        safe_idx = int(idx) % len(files)
        rel = files[safe_idx]
        dst = self._local_ref_path(rel)
        if dst.exists() and dst.stat().st_size > 0:
            return dst

        hf_cand = self._hf_cached_path(rel)
        if hf_cand is not None:
            return hf_cand

        if not allow_download:
            return None

        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".tmp")
        url = f"{HF_WLASL_BASE}/{rel}"
        req = urllib.request.Request(url, headers={"User-Agent": "SignMamba-ASL/1.0"})
        with urllib.request.urlopen(req, timeout=25) as r, open(tmp, "wb") as f:
            while True:
                chunk = r.read(256 * 1024)
                if not chunk:
                    break
                f.write(chunk)
        os.replace(tmp, dst)
        return dst

    def list_ref_videos(self, sign: str) -> dict:
        w_gloss, files = self.get_ref_filepaths(sign)
        clips = [
            {
                "idx": i,
                "filepath": rel,
                "filename": Path(rel).name,
                "cached": self.is_cached(rel),
                "url": f"/ref_video/{sign}?idx={i}",
            }
            for i, rel in enumerate(files)
        ]
        return {
            "sign": sign,
            "wlasl_gloss": w_gloss,
            "video_count": len(clips),
            "gislr_samples": int(self.gislr_counts.get(sign, 0)),
            "clips": clips,
        }

    def get_summary(self, custom_counts: Optional[Dict[str, int]] = None) -> dict:
        custom_counts = custom_counts or {}
        g_vals = list(self.gislr_counts.values())
        w_vals = [len(v) for v in self.wlasl_index.values()]
        gislr_with_ref = sum(1 for s in self.gislr_counts if self.resolve_wlasl_gloss(s) is not None)
        return {
            "gislr_total_signs": len(self.gislr_counts),
            "gislr_total_samples": int(sum(g_vals)),
            "gislr_min_samples": int(min(g_vals)) if g_vals else 0,
            "gislr_max_samples": int(max(g_vals)) if g_vals else 0,
            "gislr_with_wlasl_ref_videos": int(gislr_with_ref),
            "wlasl_total_signs": len(self.wlasl_index),
            "wlasl_total_videos": int(sum(w_vals)),
            "wlasl_min_videos": int(min(w_vals)) if w_vals else 0,
            "wlasl_max_videos": int(max(w_vals)) if w_vals else 0,
            "fingerspell_static_letters": len(self.alphabet_counts),
            "fingerspell_dynamic_letters": 2,
            "fingerspell_total_samples": int(sum(self.alphabet_counts.values())),
            "continuous_gloss_vocab": int(self.continuous_vocab_total),
            "custom_enrolled_signs": len(custom_counts),
            "custom_enrolled_samples": int(sum(custom_counts.values())),
        }

    def get_catalog(
        self,
        query: str = "",
        only_gislr: bool = False,
        custom_counts: Optional[Dict[str, int]] = None,
        limit: int = 300,
    ) -> dict:
        custom_counts = custom_counts or {}
        q = str(query or "").strip().lower()
        all_signs = set(self.gislr_counts.keys())
        if not only_gislr:
            all_signs |= set(self.wlasl_index.keys())
        all_signs |= set(custom_counts.keys())

        items = []
        for s in sorted(all_signs):
            if q and q not in s.lower():
                continue
            w_gloss, w_files = self.get_ref_filepaths(s)
            g_cnt = int(self.gislr_counts.get(s, 0))
            c_cnt = int(custom_counts.get(s.lower().replace(" ", "_"), 0))
            items.append(
                {
                    "sign": s,
                    "in_gislr": s in self.gislr_counts,
                    "gislr_samples": g_cnt,
                    "wlasl_videos": len(w_files),
                    "wlasl_gloss": w_gloss,
                    "custom_samples": c_cnt,
                    "total_samples": g_cnt + len(w_files) + c_cnt,
                }
            )
            if len(items) >= limit:
                break

        return {
            "summary": self.get_summary(custom_counts=custom_counts),
            "count": len(items),
            "items": items,
        }
