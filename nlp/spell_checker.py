"""
BITS Pilani – M.Tech AI & ML | NLP Applications Assignment (PS-C) | Group 151

Purpose:
    Spell-checking module built on SymSpell with:
    - Detection of misspelled words and ranked candidate suggestions
    - Original and corrected word reporting
    - Preservation of original capitalization and surrounding punctuation
    - Protection of abbreviations, mid-sentence proper nouns, and custom dictionary terms
    - Confidence-based and short-token gating to avoid overcorrection
"""

from dataclasses import dataclass, asdict
import os
import re
from pathlib import Path
from typing import Any
import symspellpy
from symspellpy import SymSpell, Verbosity

DEFAULT_CUSTOM_DICT = Path("data/custom_dictionary.txt")

COMMON_ABBREVIATIONS = {
    "dr", "mr", "mrs", "ms", "prof", "sr", "jr", "st",
    "inc", "ltd", "corp", "co", "vs", "etc", "eg", "ie",
    "dept", "govt", "fig", "vol", "no", "ed", "u.s", "u.k",
}


@dataclass
class SpellIssue:
    original_word: str
    corrected_word: str
    confidence: float
    auto_applied: bool
    suggestions: list[dict[str, Any]]
    start_char: int
    end_char: int
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _apply_casing(original: str, replacement: str) -> str:
    """Preserve original capitalization pattern on a replacement word."""
    if not original or not replacement:
        return replacement
    if original.isupper() and len(original) > 1:
        return replacement.upper()
    if original[0].isupper():
        return replacement.capitalize()
    return replacement.lower()


def _split_affixes(token: str) -> tuple[str, str, str]:
    """Separate leading non-word chars, core word, and trailing non-word chars."""
    match = re.match(r"^([^A-Za-z']*)([A-Za-z']+)([^A-Za-z']*)$", token)
    if not match:
        return "", token, ""
    return match.group(1), match.group(2), match.group(3)


class SpellCheckerEngine:
    """SymSpell-backed spell checker with custom allowlist and confidence guards."""

    def __init__(
        self,
        custom_dict_path: Path = DEFAULT_CUSTOM_DICT,
        max_edit_distance: int = 2,
        min_auto_confidence: float = 0.78,
    ) -> None:
        self.max_edit_distance = max_edit_distance
        self.min_auto_confidence = min_auto_confidence
        self.custom_words: set[str] = self._load_custom_dictionary(custom_dict_path)
        self.sym_spell = SymSpell(max_dictionary_edit_distance=max_edit_distance, prefix_length=7)
        self._loaded = False
        self._load_dictionary()

    @staticmethod
    def _load_custom_dictionary(path: Path) -> set[str]:
        words: set[str] = set()
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                cleaned = line.strip().lower()
                if cleaned and not cleaned.startswith("#"):
                    words.add(cleaned)
        return words

    def add_custom_words(self, words: list[str]) -> None:
        """Add custom words at runtime and register them in SymSpell."""
        for w in words:
            low = w.strip().lower()
            if low and low.isalpha():
                self.custom_words.add(low)
                if self._loaded:
                    self.sym_spell.create_dictionary_entry(low, 1_000_000)

    def _load_dictionary(self) -> None:
        dict_path = os.path.join(os.path.dirname(symspellpy.__file__), "frequency_dictionary_en_82_765.txt")
        if not os.path.exists(dict_path):
            raise FileNotFoundError(f"Bundled SymSpell dictionary not found: {dict_path}")
        self._loaded = self.sym_spell.load_dictionary(dict_path, term_index=0, count_index=1)
        for word in sorted(self.custom_words):
            self.sym_spell.create_dictionary_entry(word, 1_000_000)

    def _compute_confidence(self, word_lower: str, best_term: str, edit_dist: int) -> float:
        """Heuristic confidence score in [0.0, 1.0] based on edit distance and similarity."""
        if word_lower == best_term:
            return 1.0
        max_len = max(len(word_lower), len(best_term), 1)
        similarity = max(0.0, 1.0 - (edit_dist / max_len))
        dist_penalty = 0.0 if edit_dist == 1 else (0.25 if edit_dist == 2 else 0.55)
        short_penalty = 0.20 if len(word_lower) <= 3 else 0.0
        score = max(0.05, min(0.99, similarity - dist_penalty - short_penalty + 0.15))
        return round(score, 3)

    def check_sentence(self, sentence: str) -> dict[str, Any]:
        """
        Inspect a single sentence for spelling errors.
        Returns original sentence, corrected sentence (applying only high-confidence
        non-proper-noun, non-abbreviation edits), and detailed spelling issue records.
        """
        issues: list[SpellIssue] = []
        rebuilt_parts: list[str] = []

        for match in re.finditer(r"\S+", sentence):
            token = match.group(0)
            tok_start, tok_end = match.span()
            lead, core, trail = _split_affixes(token)

            if not core or len(core) <= 1 or not core.replace("'", "").isalpha():
                rebuilt_parts.append(token)
                continue

            lower_core = core.lower()
            is_sentence_start = tok_start == 0
            is_mid_sentence_capitalized = (not is_sentence_start) and core[0].isupper()
            is_abbreviation = lower_core in COMMON_ABBREVIATIONS or (
                "." in trail and len(lower_core) <= 4 and core[0].isupper()
            )

            # Protect custom dictionary terms, abbreviations, and mid-sentence proper nouns
            if lower_core in self.custom_words or is_mid_sentence_capitalized or is_abbreviation:
                rebuilt_parts.append(token)
                continue

            # Exact dictionary hit check
            exact_hits = self.sym_spell.lookup(lower_core, Verbosity.TOP, max_edit_distance=0)
            if exact_hits and exact_hits[0].term == lower_core:
                rebuilt_parts.append(token)
                continue

            raw_suggestions = self.sym_spell.lookup(
                lower_core, Verbosity.CLOSEST, max_edit_distance=self.max_edit_distance
            )

            ranked: list[dict[str, Any]] = []
            for s in raw_suggestions[:5]:
                conf = self._compute_confidence(lower_core, s.term, s.distance)
                ranked.append({
                    "candidate": _apply_casing(core, s.term),
                    "edit_distance": s.distance,
                    "frequency": s.count,
                    "confidence": conf,
                })

            if ranked:
                top_item = ranked[0]
                top_conf = top_item["confidence"]
                short_word_ok = len(lower_core) > 3 or (top_item["edit_distance"] == 1 and top_conf >= 0.85)
                auto_ok = (top_conf >= self.min_auto_confidence) and short_word_ok
                chosen_core = top_item["candidate"] if auto_ok else core
                rebuilt_token = f"{lead}{chosen_core}{trail}"
                explanation = (
                    f"Replaced '{core}' with '{chosen_core}' (confidence={top_conf})."
                    if auto_ok
                    else f"Possible typo '{core}' (confidence={top_conf}); left unchanged. Suggestions: {[r['candidate'] for r in ranked[:3]]}."
                )
                issues.append(
                    SpellIssue(
                        original_word=core,
                        corrected_word=chosen_core,
                        confidence=top_conf,
                        auto_applied=auto_ok,
                        suggestions=ranked,
                        start_char=tok_start,
                        end_char=tok_end,
                        explanation=explanation,
                    )
                )
                rebuilt_parts.append(rebuilt_token)
            else:
                rebuilt_parts.append(token)
                issues.append(
                    SpellIssue(
                        original_word=core,
                        corrected_word=core,
                        confidence=0.0,
                        auto_applied=False,
                        suggestions=[],
                        start_char=tok_start,
                        end_char=tok_end,
                        explanation=f"Unrecognized spelling '{core}' with no high-confidence suggestions; kept as-is.",
                    )
                )

        corrected_sentence = " ".join(rebuilt_parts)
        corrected_sentence = re.sub(r"\s+([.,!?;:])", r"\1", corrected_sentence)

        return {
            "original": sentence,
            "corrected": corrected_sentence,
            "has_spelling_errors": len(issues) > 0,
            "spelling_errors": [i.to_dict() for i in issues],
        }


