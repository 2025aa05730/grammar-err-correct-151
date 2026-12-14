"""
BITS Pilani – M.Tech AI & ML | NLP Applications Assignment (PS-C) | Group 151

Purpose:
    End-to-end NLP orchestration pipeline combining sentence segmentation,
    SymSpell spelling check, spaCy/rule-based grammar detection, error
    classification, targeted correction, and overcorrection validation.
"""

from typing import Any
from nlp.preprocessing import split_into_sentences
from nlp.spell_checker import SpellCheckerEngine
from nlp.grammar_detector import GrammarDetector
from nlp.error_classifier import ErrorClassifier
from nlp.correction_engine import CorrectionEngine
from nlp.correction_validator import CorrectionValidator

VALID_MODES = {"both", "grammar", "spell"}


class GrammarSpellPipeline:
    """Unified grammar and spelling detection + correction pipeline."""

    def __init__(self, model_name: str = "en_core_web_sm") -> None:
        self.spell_checker = SpellCheckerEngine()
        self.grammar_detector = GrammarDetector(model_name=model_name)
        self.error_classifier = ErrorClassifier()
        self.correction_engine = CorrectionEngine(model_name=model_name)
        self.validator = CorrectionValidator()

    @staticmethod
    def _normalize_mode(mode: str | None) -> str:
        if not isinstance(mode, str):
            return "both"
        m = mode.strip().lower()
        aliases = {
            "all": "both",
            "grammar+spell": "both",
            "grammar_and_spell": "both",
            "spell_check": "spell",
            "spelling": "spell",
            "grammar_only": "grammar",
            "spell_only": "spell",
        }
        m = aliases.get(m, m)
        return m if m in VALID_MODES else "both"

    def analyze_sentence(self, sentence: str, mode: str = "both") -> dict[str, Any]:
        """Run detection, classification, correction, and validation on one sentence."""
        active_mode = self._normalize_mode(mode)
        run_spell = active_mode in {"both", "spell"}
        run_grammar = active_mode in {"both", "grammar"}

        if run_spell:
            spell_res = self.spell_checker.check_sentence(sentence)
            after_spell = spell_res["corrected"]
            spelling_errors = spell_res["spelling_errors"]
        else:
            spell_res = {"corrected": sentence, "spelling_errors": []}
            after_spell = sentence
            spelling_errors = []

        if run_grammar:
            raw_findings = self.grammar_detector.detect(after_spell)
            classified_findings: list[dict[str, Any]] = []
            for item in raw_findings:
                enriched = dict(item)
                enriched["error_category"] = self.error_classifier.classify_issue(enriched)
                classified_findings.append(enriched)

            after_grammar, applied_grammar_edits = self.correction_engine.apply_grammar_fixes(
                after_spell, classified_findings
            )
            grammar_categories = self.error_classifier.summarize_categories(classified_findings)
        else:
            classified_findings = []
            after_grammar = after_spell
            applied_grammar_edits = []
            grammar_categories = []

        has_issues = bool(spelling_errors or classified_findings)
        candidate_before_validation = after_grammar
        val_res = self.validator.validate(sentence, candidate_before_validation, has_issues)

        categories: list[str] = []
        if spelling_errors:
            categories.append("Spelling error")
        for c in grammar_categories:
            if c not in categories:
                categories.append(c)

        return {
            "original": sentence,
            "mode": active_mode,
            "after_spell_check": after_spell,
            "candidate_before_validation": candidate_before_validation,
            "corrected": val_res["final_text"],
            "has_errors": has_issues,
            "categories": categories,
            "spelling_errors": spelling_errors,
            "grammar_errors": classified_findings,
            "applied_grammar_edits": applied_grammar_edits,
            "validation": val_res,
        }

    def analyze_text(self, text: str, mode: str = "both") -> dict[str, Any]:
        """Analyze multi-sentence input text and return per-sentence and overall results."""
        active_mode = self._normalize_mode(mode)
        sentences = split_into_sentences(text)
        sentence_results = [self.analyze_sentence(s, mode=active_mode) for s in sentences]
        corrected_full = " ".join(r["corrected"] for r in sentence_results)

        all_categories: list[str] = []
        total_spelling = 0
        total_grammar = 0

        for r in sentence_results:
            total_spelling += len(r["spelling_errors"])
            total_grammar += len(r["grammar_errors"])
            for c in r["categories"]:
                if c not in all_categories:
                    all_categories.append(c)

        return {
            "original_text": text,
            "corrected_text": corrected_full,
            "mode": active_mode,
            "sentence_count": len(sentence_results),
            "total_spelling_errors": total_spelling,
            "total_grammar_errors": total_grammar,
            "categories": all_categories,
            "sentences": sentence_results,
        }
