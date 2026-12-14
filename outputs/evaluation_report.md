# Group 151 - Grammar & Spell Checker Evaluation Report

## 1. Held-Out 90-Sentence Evaluation Benchmark (Mode Comparison)
| Mode | Precision | Recall | F0.5 | GLEU | Exact Target Match | Detection Acc. | Token Overlap Proxy | Overcorrection (40 Controls) | Mean Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full Pipeline (`both`) | 0.9636 | 0.8833 | 0.9464 | 0.9624 | 82/90 (91.11%) | 94.44% | 100.00% | 0.00% (0/40) | 8.69 |
| Grammar Only (`grammar`) | 0.9592 | 0.7833 | 0.9180 | 0.9386 | 78/90 (86.67%) | 92.22% | 97.78% | 0.00% (0/40) | 7.94 |
| Spell Only (`spell`) | 0.6250 | 0.0833 | 0.2717 | 0.7850 | 42/90 (46.67%) | 54.44% | 98.89% | 0.00% (0/40) | 0.04 |

### Sentence-Level Error Detection Confusion Matrix (`both` Mode, 90 Sentences)
- **TP (Error sentences flagged):** 45 | **FP (Valid controls overcorrected):** 0 | **TN (Valid controls preserved):** 40 | **FN (Error sentences missed):** 5
- **Overcorrected Valid Controls (`both` mode):** []

## 2. Comparative Analysis (Basic Correction vs Overcorrection Prevention)
Basic correction (rule/SymSpell edits before CorrectionValidator) versus correction with overcorrection prevention (final guarded output).

| Configuration | Precision | Recall | F0.5 | GLEU | Exact Match | Overcorrection (Controls) |
|---|---:|---:|---:|---:|---:|---:|
| Basic correction (no overcorrection guard) | 0.9636 | 0.8833 | 0.9464 | 0.9624 | 82/90 (91.11%) | 0.00% (0/40) |
| Correction + overcorrection prevention | 0.9636 | 0.8833 | 0.9464 | 0.9624 | 82/90 (91.11%) | 0.00% (0/40) |

### Sample Outputs
| Input | Without Validator | With Validator | Note |
|---|---|---|---|
| The students completed their assignments. | The students completed their assignments. | The students completed their assignments. | Valid control sentence; guard should preserve original text. |
| She go to college every day. | She goes to college every day. | She goes to college every day. | True error; both configurations should apply the SV agreement fix. |

## 3. Stratified C4 Test Split Summary (210 Rows, `both` Mode)
- **C4 Precision / Recall / F0.5 / GLEU:** 0.2500 / 0.0267 / 0.0935 / 0.6534
- **C4 Exact Match / Edit Rate:** 0.00% / 20.48%
- **Latency (ms/sentence):** mean=8.0 ms, median=7.77 ms, p95=12.06 ms

## 4. Sample Failure Cases (Error Analysis)
| Failure Type | Source | Expected | Actual / Notes |
|---|---|---|---|
| Grammatical error not detected | The professor explain the concept clearly. | ...explains... | Left as explain (noun-subject SV gap). |
| Incorrect / meaning-changing correction | She always is carefull with diffs. | She is always careful with diffs. | Word order fixed, but SymSpell chose carefully instead of careful. |
| Unnecessary correction (historical valid control) | NLTK tokenizes sentences while preserving trailing punctuation. | Unchanged | Before dictionary fix: tokenizes → tokenized. Now blocked (0/40). |
| C4 paraphrase mismatch | Ammin anti ageing cream sure safery.. | ponds anti ageing cream for sure.. | C4 target rewrites brand/collocation beyond minimal edits. |
