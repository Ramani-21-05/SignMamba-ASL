"""CLI tool for end-to-end ASL video translation, isolated recognition, or fingerspelling."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from SignMamba_ASL.core.pipeline import SignMambaASLPipeline


def main():
    ap = argparse.ArgumentParser(description="SignMamba-ASL Video Translator & Recognizer")
    ap.add_argument("video", help="Path to an ASL video file (.mp4, .webm, .avi)")
    ap.add_argument("--mode", choices=["continuous", "isolated", "fingerspell"], default="continuous")
    ap.add_argument("--no-t5", action="store_true", help="Disable T5 sentence generation (CTC+BoW only)")
    args = ap.parse_args()

    pipe = SignMambaASLPipeline(enable_t5=not args.no_t5, default_mode=args.mode)
    res = pipe.process_video_file(args.video, mode=args.mode)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
