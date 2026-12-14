"""
BITS Pilani – M.Tech AI & ML | NLP Applications Assignment (PS-C) | Group 151

Purpose:
    Linguistic grammar error detector using spaCy (en_core_web_sm) and targeted
    rule-based checks covering subject-verb agreement, verb tense and aspect,
    article and determiner errors, preposition errors, pronoun agreement,
    incorrect word order, and singular/plural noun errors while preserving
    context and valid sentences.
"""

import re
from typing import Any
import spacy

VALID_CATEGORIES = [
    "Subject-verb agreement",
    "Verb tense and aspect",
    "Article and determiner errors",
    "Preposition errors",
    "Pronoun agreement",
    "Incorrect word order",
    "Singular and plural noun errors",
]

# Preposition mismatches for common English collocations
PREPOSITION_FIXES: dict[tuple[str, str], tuple[str, str]] = {
    ("interested", "on"): ("in", "Use 'interested in' rather than 'interested on'."),
    ("good", "in"): ("at", "Use 'good at' rather than 'good in' for skills/subjects."),
    ("depend", "of"): ("on", "Use 'depend on' rather than 'depend of'."),
    ("depends", "of"): ("on", "Use 'depends on' rather than 'depends of'."),
    ("married", "with"): ("to", "Use 'married to' rather than 'married with'."),
    ("different", "than"): ("from", "Use 'different from' rather than 'different than' in standard usage."),
}

# Redundant prepositions after transitive verbs that take a direct object
REDUNDANT_AFTER_VERB: dict[str, str] = {
    "discussed": "about",
    "discuss": "about",
    "entered": "into",
    "enter": "into",
    "comprise": "of",
    "comprises": "of",
    "order": "for",
    "ordered": "for",
}

SINGULAR_PRONOUNS = {"he", "she", "it"}
PLURAL_PRONOUNS = {"they", "we"}

PAST_TIME_MARKERS = {"yesterday", "ago", "last night", "last week", "last year", "in 2020", "earlier"}

# Distributive/indefinite singular antecedents paired with plural 'their'
class GrammarDetector:
    """spaCy + rule-based grammatical error detector."""

    def __init__(self, model_name: str = "en_core_web_sm") -> None:
        self.nlp = spacy.load(model_name)

    def detect(self, sentence: str) -> list[dict[str, Any]]:
        """Return candidate grammar error dicts for a single sentence."""
        findings: list[dict[str, Any]] = []
        doc = self.nlp(sentence)
        sent_low = sentence.lower()

        # 1. Subject-verb agreement (pronoun subject + auxiliary/verb number mismatch)
        for tok in doc:
            if tok.dep_ == "nsubj" and tok.text.lower() in SINGULAR_PRONOUNS | PLURAL_PRONOUNS:
                subj_low = tok.text.lower()
                head = tok.head
                aux_children = [c for c in head.children if c.dep_ in {"aux", "auxpass"}]
                target_verb = aux_children[0] if aux_children else head

                t_low = target_verb.text.lower()
                if subj_low in SINGULAR_PRONOUNS:
                    if t_low in {"are", "were", "have", "do"}:
                        fix_map = {"are": "is", "were": "was", "have": "has", "do": "does"}
                        findings.append({
                            "error_category": "Subject-verb agreement",
                            "original_span": f"{tok.text} ... {target_verb.text}" if tok.i + 1 != target_verb.i else f"{tok.text} {target_verb.text}",
                            "error_text": target_verb.text,
                            "suggested_text": fix_map[t_low],
                            "token_index": target_verb.i,
                            "explanation": f"Singular subject '{tok.text}' requires '{fix_map[t_low]}' instead of '{target_verb.text}'.",
                        })
                    elif (
                        target_verb.pos_ == "VERB"
                        and target_verb.tag_ == "VBP"
                        and not any(c.tag_ == "MD" for c in head.children)
                        and t_low not in {"am", "is", "are", "was", "were", "have", "has", "had", "do", "does", "did"}
                        and re.fullmatch(r"[a-z]+", t_low)
                        and not t_low.endswith("s")
                    ):
                        suggested = f"{t_low}es" if t_low.endswith(("o", "ch", "sh", "x", "z")) else f"{t_low}s"
                        findings.append({
                            "error_category": "Subject-verb agreement",
                            "original_span": f"{tok.text} {target_verb.text}",
                            "error_text": target_verb.text,
                            "suggested_text": suggested,
                            "token_index": target_verb.i,
                            "explanation": f"Third-person singular subject '{tok.text}' in present tense takes '{suggested}'.",
                        })
                elif subj_low in PLURAL_PRONOUNS:
                    if t_low in {"is", "was", "has", "does"}:
                        fix_map = {"is": "are", "was": "were", "has": "have", "does": "do"}
                        findings.append({
                            "error_category": "Subject-verb agreement",
                            "original_span": f"{tok.text} ... {target_verb.text}" if tok.i + 1 != target_verb.i else f"{tok.text} {target_verb.text}",
                            "error_text": target_verb.text,
                            "suggested_text": fix_map[t_low],
                            "token_index": target_verb.i,
                            "explanation": f"Plural subject '{tok.text}' requires '{fix_map[t_low]}' instead of '{target_verb.text}'.",
                        })

            # Quantifier/subject like 'each student have' or 'the results ... is'
            if tok.dep_ == "nsubj" and tok.pos_ == "NOUN":
                head = tok.head
                aux_children = [c for c in head.children if c.dep_ in {"aux", "auxpass"}]
                verb_tok = aux_children[0] if aux_children else head
                v_low = verb_tok.text.lower()
                has_each_every = any(
                    anc.text.lower() in {"each", "every"} or any(ch.text.lower() in {"each", "every"} for ch in anc.children)
                    for anc in [tok, head]
                )
                if has_each_every and v_low in {"have", "are", "were"}:
                    fix_v = {"have": "has", "are": "is", "were": "was"}[v_low]
                    findings.append({
                        "error_category": "Subject-verb agreement",
                        "original_span": f"{tok.text} {verb_tok.text}",
                        "error_text": verb_tok.text,
                        "suggested_text": fix_v,
                        "token_index": verb_tok.i,
                        "explanation": f"Distributive/singular subject '{tok.text}' requires '{fix_v}' instead of '{verb_tok.text}'.",
                    })
                elif "Plur" in tok.morph.get("Number") and not any(
                    ch.dep_ == "prep" and ch.text.lower() == "of" for ch in tok.children
                ):
                    if v_low in {"is", "was", "has"}:
                        fix_v = {"is": "are", "was": "were", "has": "have"}[v_low]
                        findings.append({
                            "error_category": "Subject-verb agreement",
                            "original_span": f"{tok.text} {verb_tok.text}",
                            "error_text": verb_tok.text,
                            "suggested_text": fix_v,
                            "token_index": verb_tok.i,
                            "explanation": f"Plural subject '{tok.text}' requires '{fix_v}' instead of '{verb_tok.text}'.",
                        })
                elif "Plur" in tok.morph.get("Number") and any(ch.dep_ == "prep" and ch.text.lower() == "of" for ch in tok.children):
                    if v_low == "is":
                        findings.append({
                            "error_category": "Subject-verb agreement",
                            "original_span": f"{tok.text} ... {verb_tok.text}",
                            "error_text": verb_tok.text,
                            "suggested_text": "are",
                            "token_index": verb_tok.i,
                            "explanation": f"Plural head noun '{tok.text}' takes plural verb 'are' rather than 'is'.",
                        })

        # 2. Article and determiner errors ('an university', 'a apple')
        vowel_sound_words = {"hour", "honest", "heir"}
        consonant_sound_starts = ("uni", "use", "eur", "one")
        for i in range(len(doc) - 1):
            cur = doc[i]
            nxt = doc[i + 1]
            if not nxt.is_alpha:
                continue
            c_low = cur.text.lower()
            n_low = nxt.text.lower()
            if c_low == "an":
                if any(n_low.startswith(p) for p in consonant_sound_starts) and n_low not in vowel_sound_words:
                    findings.append({
                        "error_category": "Article and determiner errors",
                        "original_span": f"{cur.text} {nxt.text}",
                        "error_text": cur.text,
                        "suggested_text": "a",
                        "token_index": cur.i,
                        "explanation": f"Use indefinite article 'a' before consonant-sound word '{nxt.text}' instead of 'an'.",
                    })
            elif c_low == "a":
                if n_low[0] in {"a", "e", "i", "o", "u"} and not any(n_low.startswith(p) for p in consonant_sound_starts):
                    findings.append({
                        "error_category": "Article and determiner errors",
                        "original_span": f"{cur.text} {nxt.text}",
                        "error_text": cur.text,
                        "suggested_text": "an",
                        "token_index": cur.i,
                        "explanation": f"Use indefinite article 'an' before vowel-sound word '{nxt.text}' instead of 'a'.",
                    })

        # 3. Preposition errors (mismatched prepositions & redundant post-verb prepositions)
        for i, tok in enumerate(doc):
            t_low = tok.text.lower()
            if t_low in REDUNDANT_AFTER_VERB and i + 1 < len(doc):
                nxt = doc[i + 1]
                if nxt.text.lower() == REDUNDANT_AFTER_VERB[t_low]:
                    findings.append({
                        "error_category": "Preposition errors",
                        "original_span": f"{tok.text} {nxt.text}",
                        "error_text": nxt.text,
                        "suggested_text": "",
                        "token_index": nxt.i,
                        "explanation": f"Verb '{tok.text}' is typically transitive and does not need '{nxt.text}'.",
                    })
            if tok.pos_ == "ADP":
                prev_words = [doc[j].text.lower() for j in range(max(0, i - 3), i) if doc[j].is_alpha]
                for pw in reversed(prev_words):
                    if (pw, t_low) in PREPOSITION_FIXES:
                        rep, exp = PREPOSITION_FIXES[(pw, t_low)]
                        findings.append({
                            "error_category": "Preposition errors",
                            "original_span": f"{pw} ... {tok.text}",
                            "error_text": tok.text,
                            "suggested_text": rep,
                            "token_index": tok.i,
                            "explanation": exp,
                        })
                        break

        # 4. Verb tense and aspect (present perfect 'have/has seen' with explicit past time marker)
        if any(marker in sent_low for marker in PAST_TIME_MARKERS):
            for i in range(len(doc) - 1):
                aux = doc[i]
                part = doc[i + 1]
                if aux.text.lower() in {"have", "has"} and part.pos_ == "VERB" and part.tag_ == "VBN":
                    past_map = {"seen": "saw", "gone": "went", "done": "did", "eaten": "ate", "written": "wrote", "taken": "took"}
                    p_low = part.text.lower()
                    if p_low in past_map:
                        findings.append({
                            "error_category": "Verb tense and aspect",
                            "original_span": f"{aux.text} {part.text}",
                            "error_text": f"{aux.text} {part.text}",
                            "suggested_text": past_map[p_low],
                            "token_index": aux.i,
                            "remove_next_token": True,
                            "explanation": f"Simple past ('{past_map[p_low]}') fits explicit past-time context better than '{aux.text} {part.text}'.",
                        })

        # 5. Singular and plural noun errors (numeric determiners > 1 with singular noun)
        plural_numerals = {"two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "several", "many", "few"}
        for i in range(len(doc) - 1):
            det = doc[i]
            noun = doc[i + 1]
            if det.text.lower() in plural_numerals and noun.pos_ == "NOUN" and noun.tag_ == "NN":
                n_low = noun.text.lower()
                if re.fullmatch(r"[a-z]+", n_low) and not n_low.endswith("s"):
                    plur = f"{n_low}es" if n_low.endswith(("o", "ch", "sh", "x", "z")) else f"{n_low}s"
                    findings.append({
                        "error_category": "Singular and plural noun errors",
                        "original_span": f"{det.text} {noun.text}",
                        "error_text": noun.text,
                        "suggested_text": plur,
                        "token_index": noun.i,
                        "explanation": f"Plural determiner '{det.text}' requires plural noun '{plur}' instead of singular '{noun.text}'.",
                    })

        # 6. Pronoun agreement (object pronoun used as subject or 'their' after 'each/every <singular noun>')
        for i, tok in enumerate(doc):
            t_low = tok.text.lower()
            if tok.dep_ == "nsubj" and t_low in {"him", "her", "them", "me", "us"}:
                subj_fix = {"him": "he", "her": "she", "them": "they", "me": "I", "us": "we"}[t_low]
                findings.append({
                    "error_category": "Pronoun agreement",
                    "original_span": tok.text,
                    "error_text": tok.text,
                    "suggested_text": subj_fix,
                    "token_index": tok.i,
                    "explanation": f"Subject position requires subjective pronoun '{subj_fix}' rather than '{tok.text}'.",
                })

        # 7. Incorrect word order (adverb after 'be' verb, e.g., 'she always is' -> 'she is always')
        for i in range(len(doc) - 1):
            cur = doc[i]
            nxt = doc[i + 1]
            if cur.text.lower() in {"always", "often", "never", "sometimes", "rarely"} and nxt.text.lower() in {"is", "are", "am", "was", "were"}:
                findings.append({
                    "error_category": "Incorrect word order",
                    "original_span": f"{cur.text} {nxt.text}",
                    "error_text": f"{cur.text} {nxt.text}",
                    "suggested_text": f"{nxt.text} {cur.text.lower()}",
                    "token_index": cur.i,
                    "remove_next_token": True,
                    "explanation": f"Frequency adverb '{cur.text}' typically follows auxiliary/linking verb '{nxt.text}' ('{nxt.text} {cur.text.lower()}').",
                })

        return findings




