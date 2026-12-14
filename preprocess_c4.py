"""
BITS Pilani – M.Tech AI & ML | NLP Applications Assignment (PS-C) | Group 151

Purpose:
    Stream the raw C4_200M TSV shard (dataset/raw/C4_200M.tsv-00000-of-00010)
    line-by-line so an 8 GB RAM Windows CPU laptop is not overloaded, filter clean
    source-target sentence pairs while preserving grammatical cues (casing,
    punctuation, tense, number, and word order), tag candidate grammatical error
    categories across all seven target categories, deduplicate sources to prevent
    data leakage, and write reproducible train/val/test CSV splits plus a summary
    JSON into dataset/processed/.
"""

import csv
import hashlib
import json
import re
from pathlib import Path
import nltk

RAW_FILE = Path("dataset/raw/C4_200M.tsv-00000-of-00010")
OUT_DIR = Path("dataset/processed")

# Caps to keep execution fast and memory low on an 8 GB laptop
MAX_SCANNED_ROWS = 250_000
MAX_KEPT_ROWS = 7_000  # ~1,000 per target category if balanced


def ensure_nltk_punkt() -> None:
    """Ensure NLTK sentence tokenizer resources are available locally."""
    for pkg in ("punkt_tab", "punkt"):
        try:
            nltk.data.find(f"tokenizers/{pkg}")
            return
        except LookupError:
            pass
    nltk.download("punkt_tab", quiet=True)


def split_sentences(text: str) -> list[str]:
    """Normalize internal whitespace and split text into sentences."""
    text = re.sub(r"\s+", " ", text.strip())
    if not text:
        return []
    return [s.strip() for s in nltk.sent_tokenize(text) if s.strip()]


def is_clean_pair(src: str, tgt: str) -> bool:
    """Filter non-empty, non-identical, reasonably bounded sentence pairs."""
    if not src or not tgt or src == tgt:
        return False
    if len(src) < 12 or len(src) > 220 or len(tgt) < 12 or len(tgt) > 220:
        return False
    words_src = src.split()
    words_tgt = tgt.split()
    if len(words_src) < 4 or len(words_tgt) < 4:
        return False
    # Reject heavy rewrites / noisy paraphrases where length diverges sharply
    ratio = len(words_tgt) / max(1, len(words_src))
    if ratio < 0.65 or ratio > 1.55:
        return False
    if "\ufffd" in src or "\ufffd" in tgt:
        return False
    return True


def classify_candidate_category(src: str, tgt: str) -> str | None:
    """Heuristic category tagger for sampling C4_200M pairs across 7 categories."""
    s_low = src.lower()
    t_low = tgt.lower()
    s_toks = set(re.findall(r"[a-z']+", s_low))
    t_toks = set(re.findall(r"[a-z']+", t_low))

    # 1. Article and determiner errors
    articles = {"a", "an", "the", "this", "that", "these", "those"}
    if (s_toks ^ t_toks) & articles:
        return "Article and determiner errors"

    # 2. Preposition errors
    preps = {
        "in", "on", "at", "to", "for", "from", "with", "by", "about",
        "of", "into", "onto", "over", "under", "between", "among", "during"
    }
    if (s_toks ^ t_toks) & preps:
        return "Preposition errors"

    # 3. Pronoun agreement
    pronouns = {
        "he", "him", "his", "she", "her", "hers", "it", "its",
        "they", "them", "their", "theirs", "we", "us", "our", "who", "whom"
    }
    if (s_toks ^ t_toks) & pronouns:
        return "Pronoun agreement"

    # 4. Subject-verb agreement (common be/have/do/3rd-person shifts)
    sv_markers = {"is", "are", "was", "were", "has", "have", "do", "does"}
    if (s_toks ^ t_toks) & sv_markers:
        return "Subject-verb agreement"

    # 5. Verb tense and aspect (auxiliary/tense/participle shifts)
    tense_markers = {"had", "did", "will", "would", "been", "being"}
    if (
        (s_toks ^ t_toks) & tense_markers
        or re.search(r"\b\w+(ed|ing)\b", s_low) != re.search(r"\b\w+(ed|ing)\b", t_low)
    ):
        return "Verb tense and aspect"

    # 6. Singular and plural noun errors (same word bag except plural 's' endings)
    s_words = re.findall(r"[a-z]+", s_low)
    t_words = re.findall(r"[a-z]+", t_low)
    if len(s_words) == len(t_words):
        diffs = [(a, b) for a, b in zip(s_words, t_words) if a != b]
        if len(diffs) == 1:
            a, b = diffs[0]
            if a.rstrip("s") == b.rstrip("s") and len(a.rstrip("s")) >= 3:
                return "Singular and plural noun errors"

    # 7. Incorrect word order (same token multiset, different order)
    if sorted(s_words) == sorted(t_words) and s_words != t_words:
        return "Incorrect word order"

    return None


def assign_split(key: str) -> str:
    """Deterministically assign a deduplicated source key to train/val/test."""
    digest = hashlib.md5(key.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "val"
    return "test"


def main() -> None:
    """Run streaming C4_200M sampling, filtering, splitting, and summary export."""
    if not RAW_FILE.exists():
        raise FileNotFoundError(f"Raw dataset file not found: {RAW_FILE}")

    ensure_nltk_punkt()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    categories = [
        "Subject-verb agreement",
        "Verb tense and aspect",
        "Article and determiner errors",
        "Preposition errors",
        "Pronoun agreement",
        "Incorrect word order",
        "Singular and plural noun errors",
    ]
    per_cat_cap = MAX_KEPT_ROWS // len(categories)
    counts_by_cat = {c: 0 for c in categories}
    seen_sources: set[str] = set()
    splits: dict[str, list[dict[str, str]]] = {"train": [], "val": [], "test": []}

    scanned = 0
    total_kept = 0

    with RAW_FILE.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            scanned += 1
            if scanned > MAX_SCANNED_ROWS or total_kept >= MAX_KEPT_ROWS:
                break

            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 2:
                continue

            src_raw = parts[0].strip()
            tgt_raw = parts[1].strip()

            src_sents = split_sentences(src_raw)
            tgt_sents = split_sentences(tgt_raw)
            if not src_sents or not tgt_sents:
                continue

            src = src_sents[0]
            tgt = tgt_sents[0]

            # Prevent data leakage across splits by deduplicating on source sentence
            if src in seen_sources:
                continue
            if not is_clean_pair(src, tgt):
                continue

            cat = classify_candidate_category(src, tgt)
            if not cat or counts_by_cat[cat] >= per_cat_cap:
                continue

            seen_sources.add(src)
            counts_by_cat[cat] += 1
            total_kept += 1

            split_name = assign_split(src)
            splits[split_name].append({
                "source": src,
                "target": tgt,
                "error_category": cat,
            })

    fieldnames = ["source", "target", "error_category"]
    for split_name, rows in splits.items():
        out_path = OUT_DIR / f"{split_name}.csv"
        with out_path.open("w", newline="", encoding="utf-8") as out_fh:
            writer = csv.DictWriter(out_fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    summary = {
        "group": "Group 151",
        "raw_file": str(RAW_FILE),
        "rows_scanned": scanned - 1,
        "total_kept": total_kept,
        "per_category_cap": per_cat_cap,
        "counts_by_category": counts_by_cat,
        "split_counts": {k: len(v) for k, v in splits.items()},
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
