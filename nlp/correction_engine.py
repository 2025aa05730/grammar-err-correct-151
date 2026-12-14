"""
BITS Pilani – M.Tech AI & ML | NLP Applications Assignment (PS-C) | Group 151

Purpose:
    Applies targeted grammatical corrections derived from detected linguistic
    findings while preserving original casing, punctuation spacing, and valid
    sentence structure.
"""

import re
from typing import Any
import spacy


class CorrectionEngine:
    """Applies token-aware grammatical edits to a sentence."""

    def __init__(self, model_name: str = "en_core_web_sm") -> None:
        self.nlp = spacy.load(model_name)

    @staticmethod
    def _match_case(source_word: str, replacement: str) -> str:
        if not replacement:
            return ""
        if source_word.isupper() and len(source_word) > 1:
            return replacement.upper()
        if source_word and source_word[0].isupper():
            return replacement.capitalize()
        return replacement

    def apply_grammar_fixes(self, sentence: str, findings: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
        """Apply grammar findings cleanly and return (corrected_sentence, applied_edits)."""
        if not findings:
            return sentence, []

        doc = self.nlp(sentence)
        edits_by_idx: dict[int, dict[str, Any]] = {}
        skip_indices: set[int] = set()

        for item in findings:
            idx = item.get("token_index")
            if idx is None or not isinstance(idx, int) or idx < 0 or idx >= len(doc):
                continue
            if idx in edits_by_idx:
                continue

            suggested = item.get("suggested_text", "")
            remove_next = bool(item.get("remove_next_token", False))
            orig_tok = doc[idx].text

            if suggested == "":
                replacement_text = ""
            else:
                replacement_text = self._match_case(orig_tok, suggested)

            edits_by_idx[idx] = {
                "error_category": item.get("error_category", "Subject-verb agreement"),
                "original_text": item.get("error_text", orig_tok),
                "corrected_text": replacement_text,
                "explanation": item.get("explanation", ""),
            }
            if remove_next and idx + 1 < len(doc):
                skip_indices.add(idx + 1)

        parts: list[str] = []
        applied_edits: list[dict[str, Any]] = []

        for tok in doc:
            if tok.i in skip_indices:
                continue
            if tok.i in edits_by_idx:
                edit_info = edits_by_idx[tok.i]
                rep = edit_info["corrected_text"]
                applied_edits.append(edit_info)
                if rep:
                    if parts and tok.whitespace_:
                        parts.append(rep + tok.whitespace_)
                    elif parts and not tok.whitespace_:
                        parts.append(rep)
                    else:
                        parts.append(rep + tok.whitespace_)
                else:
                    if parts and parts[-1].endswith(" ") and not tok.whitespace_:
                        parts[-1] = parts[-1].rstrip(" ")
            else:
                parts.append(tok.text_with_ws)

        corrected = "".join(parts).strip()
        corrected = re.sub(r"\s+([.,!?;:])", r"\1", corrected)
        corrected = re.sub(r"\s{2,}", " ", corrected)
        return corrected, applied_edits
