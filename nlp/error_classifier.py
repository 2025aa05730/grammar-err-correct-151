"""
BITS Pilani – M.Tech AI & ML | NLP Applications Assignment (PS-C) | Group 151

Purpose:
    Error classification helper that normalizes and assigns grammatical error
    categories across the supported taxonomy.
"""

from typing import Any

SUPPORTED_CATEGORIES = [
    "Subject-verb agreement",
    "Verb tense and aspect",
    "Article and determiner errors",
    "Preposition errors",
    "Pronoun agreement",
    "Incorrect word order",
    "Singular and plural noun errors",
]


class ErrorClassifier:
    """Classifies or normalizes error categories for detected grammar issues."""

    def classify_issue(self, issue: dict[str, Any]) -> str:
        """Return a canonical error category label for a detection finding."""
        cat = (issue.get("error_category") or "").strip()
        if cat in SUPPORTED_CATEGORIES:
            return cat

        low_cat = cat.lower()
        for valid in SUPPORTED_CATEGORIES:
            if valid.lower() == low_cat:
                return valid

        return "Subject-verb agreement"

    def summarize_categories(self, issues: list[dict[str, Any]]) -> list[str]:
        """Return deduplicated ordered list of categories present in issues."""
        seen: list[str] = []
        for item in issues:
            label = self.classify_issue(item)
            if label not in seen:
                seen.append(label)
        return seen
