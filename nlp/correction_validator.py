"""
BITS Pilani – M.Tech AI & ML | NLP Applications Assignment (PS-C) | Group 151

Purpose:
    Post-correction validation and overcorrection guard. Ensures proposed edits
    do not empty a sentence, severely distort length/meaning, or alter valid
    sentences when no real error is present.
"""

from typing import Any


class CorrectionValidator:
    """Validates candidate sentence corrections before returning final output."""

    def __init__(self, max_length_ratio_delta: float = 0.45) -> None:
        self.max_length_ratio_delta = max_length_ratio_delta

    def validate(
        self,
        original: str,
        candidate: str,
        has_detected_issues: bool,
    ) -> dict[str, Any]:
        """Return validation decision and safe final text."""
        orig_clean = original.strip()
        cand_clean = candidate.strip()

        if not cand_clean:
            return {
                "accepted": False,
                "final_text": orig_clean,
                "reason": "Candidate correction was empty; reverted to original sentence.",
            }

        if not has_detected_issues and cand_clean != orig_clean:
            return {
                "accepted": False,
                "final_text": orig_clean,
                "reason": "No spelling or grammar issues detected; guarded against unnecessary edit.",
            }

        orig_words = max(1, len(orig_clean.split()))
        cand_words = len(cand_clean.split())
        if abs(cand_words - orig_words) / orig_words > self.max_length_ratio_delta:
            return {
                "accepted": False,
                "final_text": orig_clean,
                "reason": "Candidate length diverged excessively from input; reverted to original.",
            }

        return {
            "accepted": True,
            "final_text": cand_clean,
            "reason": "Validation passed.",
        }
