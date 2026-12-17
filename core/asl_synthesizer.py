"""
ASL-to-English Post-Processor & Linguistic Synthesizer.
Handles:
  - Continuous ASL translation cleanup
  - Isolated ASL gloss sequence -> natural English sentence formatting with mood cues
  - Fingerspelling character buffer -> English word assembly
"""

import re
from typing import Dict, List


class ASLSynthesizer:
    """Pure English ASL linguistic post-processor."""

    @staticmethod
    def clean_translation(text: str) -> str:
        t = re.sub(r"\s+", " ", str(text or "")).strip()
        if not t:
            return ""
        # Capitalize first character
        t = t[0].upper() + t[1:]
        if t[-1] not in ".!?":
            t += "."
        return t

    @staticmethod
    def format_isolated_phrase(glosses: List[str], mood: str = "STATEMENT") -> Dict[str, str]:
        cleaned = [str(g).strip() for g in glosses if str(g).strip() and str(g).upper() != "STANDBY"]
        if not cleaned:
            return {"english": "Waiting for ASL signs...", "gloss_display": "", "mood": mood}

        words = [g.replace("_", " ").lower() for g in cleaned]
        sentence = " ".join(words)
        sentence = sentence[0].upper() + sentence[1:]

        if mood == "QUESTION" and not sentence.endswith("?"):
            sentence = sentence.rstrip(".!") + "?"
        elif mood == "URGENT" and not sentence.endswith("!"):
            sentence = sentence.rstrip(".?") + "!"
        elif mood == "NEGATION" and not any(w in words for w in ("not", "no", "never", "don't")):
            sentence = f"Not: {sentence}"
        elif not sentence.endswith((".", "?", "!")):
            sentence += "."

        return {
            "english": sentence,
            "gloss_display": " + ".join(w.upper() for w in words),
            "mood": mood,
        }
