"""
BITS Pilani – M.Tech AI & ML | NLP Applications Assignment (PS-C) | Group 151

Purpose:
    Grammar-preserving text preprocessing and sentence segmentation utilities.
    Intentionally avoids lowercasing, punctuation stripping, lemmatization, or
    stopword removal so grammatical cues (tense, number, articles, word order,
    and casing) remain intact for detection, classification, and correction.
"""

import re
import nltk


def ensure_nltk_punkt() -> None:
    """Ensure NLTK sentence tokenizer resources are available locally."""
    for pkg in ("punkt_tab", "punkt"):
        try:
            nltk.data.find(f"tokenizers/{pkg}")
            return
        except LookupError:
            continue
    nltk.download("punkt_tab", quiet=True)


def normalize_whitespace(text: str) -> str:
    """Collapse repeated horizontal spaces/tabs while preserving newlines and casing."""
    if not isinstance(text, str):
        return ""
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def split_into_sentences(text: str) -> list[str]:
    """Split input text into individual sentences while preserving punctuation and order."""
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return []

    ensure_nltk_punkt()
    sentences: list[str] = []
    for block in cleaned.split("\n"):
        for sent in nltk.sent_tokenize(block):
            s = sent.strip()
            if s:
                sentences.append(s)
    return sentences
