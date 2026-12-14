"""
BITS Pilani – M.Tech AI & ML | NLP Applications Assignment (PS-C) | Group 151

Purpose:
    Phase 4 standalone benchmark for individual NLP components on Windows CPU:
    1. NLTK sentence tokenization
    2. spaCy (en_core_web_sm) tokenization, POS tags, morphology, and dependencies
    3. SymSpell spell-checking lookup & ranked suggestions
    4. Hugging Face T5-small pretrained sequence-to-sequence CPU inference
    5. Optional LanguageTool availability check (requires Java/JVM if installed)

    Measures execution time and process RSS memory (if psutil is installed) and
    documents key limitations for each component.
"""

import os
import time
import nltk
import spacy
import symspellpy
import torch
from symspellpy import SymSpell, Verbosity
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

SAMPLE_PARAGRAPH = (
    "She go to college every day. They was playing cricket. "
    "I recieved the documant. The students completed their assignments."
)

GRAMMAR_SAMPLES = [
    "She go to college every day.",
    "He have completed the assignment.",
    "They was playing cricket.",
    "I am interested on NLP.",
    "He bought an university book.",
    "I have seen him yesterday.",
    "The students completed their assignments.",
]

SPELL_SAMPLES = [
    "I recieved the documant.",
    "She recieved two book yesterday.",
    "The students completed their assignments.",
]


def get_rss_mb() -> float | None:
    """Return current process resident set size (RSS) in MB if psutil is available."""
    try:
        import psutil  # type: ignore

        return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    except Exception:
        return None


def log_mem(label: str) -> None:
    """Print memory usage when detectable."""
    rss = get_rss_mb()
    if rss is not None:
        print(f"  [MEM {label}] RSS = {rss:.1f} MB")


def test_nltk() -> None:
    """Test NLTK sentence tokenization."""
    print("\n=== 1. NLTK Sentence Tokenization ===")
    t0 = time.perf_counter()
    sents = nltk.sent_tokenize(SAMPLE_PARAGRAPH)
    dt_ms = (time.perf_counter() - t0) * 1000
    print(f"  Sentences ({len(sents)}): {sents}")
    print(f"  Elapsed: {dt_ms:.2f} ms")
    print("  Limitation: Statistical Punkt sentence boundaries can mis-split abbreviations, initials, or URLs.")
    log_mem("after NLTK")


def test_spacy() -> None:
    """Test spaCy en_core_web_sm linguistic analysis."""
    print("\n=== 2. spaCy (en_core_web_sm) Linguistic Analysis ===")
    t0 = time.perf_counter()
    nlp = spacy.load("en_core_web_sm")
    load_ms = (time.perf_counter() - t0) * 1000

    t1 = time.perf_counter()
    for sent in GRAMMAR_SAMPLES[:3]:
        doc = nlp(sent)
        tokens_info = [(tok.text, tok.pos_, tok.morph.get("Number"), tok.dep_, tok.head.text) for tok in doc]
        print(f"  Sent: {sent}")
        print(f"    Tokens: {tokens_info}")
    proc_ms = (time.perf_counter() - t1) * 1000
    print(f"  Load time: {load_ms:.2f} ms | Parse time (3 sents): {proc_ms:.2f} ms")
    print("  Limitation: Small model (sm) has lighter parsing/POS accuracy than larger models and does not generate corrected text.")
    log_mem("after spaCy")


def test_symspell() -> None:
    """Test SymSpell dictionary lookup and ranked spelling suggestions."""
    print("\n=== 3. SymSpell Spelling Lookup ===")
    t0 = time.perf_counter()
    sym_spell = SymSpell(max_dictionary_edit_distance=2, prefix_length=7)
    dict_path = os.path.join(os.path.dirname(symspellpy.__file__), "frequency_dictionary_en_82_765.txt")
    if not os.path.exists(dict_path):
        print(f"  Bundled dictionary not found at {dict_path}; skipping lookup test.")
        return
    loaded = sym_spell.load_dictionary(dict_path, term_index=0, count_index=1)
    load_ms = (time.perf_counter() - t0) * 1000

    t1 = time.perf_counter()
    for sent in SPELL_SAMPLES:
        words = [w.strip(".,!?;:\"'()") for w in sent.split()]
        suggestions_map = {}
        for w in words:
            clean_w = w.lower()
            if not clean_w.isalpha():
                continue
            sugg = sym_spell.lookup(clean_w, Verbosity.CLOSEST, max_edit_distance=2)
            if not sugg or sugg[0].term != clean_w:
                suggestions_map[w] = [(s.term, s.distance, s.count) for s in sugg[:3]]
        print(f"  Sent: {sent}")
        print(f"    Candidates: {suggestions_map}")
    proc_ms = (time.perf_counter() - t1) * 1000
    print(f"  Dict loaded={loaded} in {load_ms:.2f} ms | Lookup time (3 sents): {proc_ms:.2f} ms")
    print("  Limitation: Pure edit-distance dictionary lookup lacks full sentence context and can flag proper nouns or valid names.")
    log_mem("after SymSpell")


def test_t5_small() -> None:
    """Test pretrained T5-small sequence-to-sequence inference on CPU."""
    print("\n=== 4. T5-small Pretrained Inference (CPU) ===")
    model_name = "t5-small"
    device = torch.device("cpu")
    torch.set_num_threads(min(4, os.cpu_count() or 2))

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
    model.eval()
    load_s = time.perf_counter() - t0
    print(f"  Loaded '{model_name}' on {device} in {load_s:.2f} s")
    log_mem("after T5-small load")

    subset = [
        "She go to college every day.",
        "I have seen him yesterday.",
        "The students completed their assignments.",
    ]
    t1 = time.perf_counter()
    with torch.inference_mode():
        for sent in subset:
            prompt = f"grammar: {sent}"
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=128).to(device)
            s_t0 = time.perf_counter()
            outputs = model.generate(**inputs, max_new_tokens=64, num_beams=2)
            s_dt = (time.perf_counter() - s_t0) * 1000
            decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
            print(f"  Input : {sent}")
            print(f"  Output: {decoded}  ({s_dt:.1f} ms)")
    total_ms = (time.perf_counter() - t1) * 1000
    print(f"  Total inference time (3 sents): {total_ms:.1f} ms")
    print("  Limitation: Generic pretrained t5-small without GEC fine-tuning is slower on CPU and may over-edit valid sentences.")
    log_mem("after T5-small inference")


def test_languagetool_optional() -> None:
    """Check if language-tool-python and a usable Java runtime are available."""
    print("\n=== 5. LanguageTool Optional Check ===")
    try:
        import language_tool_python  # type: ignore

        t0 = time.perf_counter()
        tool = language_tool_python.LanguageTool("en-US")
        matches = tool.check("She go to college every day.")
        dt_ms = (time.perf_counter() - t0) * 1000
        print(f"  LanguageTool available ({dt_ms:.1f} ms): {[m.ruleId for m in matches]}")
        tool.close()
    except Exception as exc:
        print(f"  LanguageTool not active/installed ({type(exc).__name__}: {exc}).")
        print("  Note: LanguageTool requires a local Java runtime (JVM); keep optional on Windows or test on BITS Prayogshala.")


def main() -> None:
    """Run all standalone Phase 4 component tests."""
    print("Group 151 – Phase 4 Standalone NLP Component Benchmark")
    log_mem("start")
    test_nltk()
    test_spacy()
    test_symspell()
    test_t5_small()
    test_languagetool_optional()


if __name__ == "__main__":
    main()
