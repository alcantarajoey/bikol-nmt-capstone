# Phase 1 Report: Corpus Cleaning, Splitting & Vocabulary Analysis
Viga (Northern Catanduanes Bikol) ↔ Southern Bikol (Baras) ↔ English, weather domain
Reproduce: `python prepare_corpus.py Weather_1.xlsx out/` (seed 42)

## 1. Source structure (input: Weather_1.xlsx, 2,682 data rows)
| Part | Rows | Notes |
|---|---|---|
| Sentence pairs | 1,500 | English / Viga / Southern, rows 2–1501 |
| Word lexicon | 1,182 | Single-word entries; cols D–E hold alternate Viga/Southern translations |

The sentence block is the parallel corpus. The lexicon is kept separate in `lexicon_clean.csv` so word-level entries can never leak into the test set. It is useful for training-time augmentation or a glossary.

## 2. Cleaning (Task 1.2)
- Unicode NFC, stray HTML/control/zero-width characters removed, curly quotes and dashes unified, whitespace collapsed, space-before-punctuation removed (52 whitespace issues fixed).
- Exact and normalized duplicates: **0 found** in sentences, 0 in the lexicon.
- 3 lexicon rows dropped (no Bikol translation). 0 sentence rows dropped.
- **Dialect spelling was deliberately not standardized.** Differences such as `baray`/`balay`, `uran`/`ulan` and `aldaw`/`ardaw` are the systematic r/l and lexical contrasts between Viga and Southern. Normalizing them would erase the signal the model must learn.
- The glottal-stop apostrophe (`ga'bi`, `ba'go`) is kept, but its use is inconsistent (`mu'na` vs `muna`).

**Items for your team to decide (flagged, not changed):**
- 15 sentence cells have no final punctuation, and a few start lowercase (e.g. s0263, s1304).
- 106 pairs (7.1%) have identical Viga and Southern text. They are valid but give no contrast signal.
- Inconsistent Viga spellings of the same word (`gauran`/`gauuran`/`uuran`) still need a spelling convention decision.

## 3. Split (Task 1.3): 70 / 15 / 15
| Split | Pairs |
|---|---|
| Train | 1,050 |
| Validation | 225 |
| Test | 225 |

Rows sharing any identical normalized side (English, Viga or Southern) are grouped and kept in the same split.

**Leakage audit:** 0 exact overlaps between validation/test and train on any language side. The highest English fuzzy similarity of any test sentence to a train sentence is 0.94 (0.89% of test sentences ≥ 0.90). These are template-style sentences ("It is X today"), so some near-paraphrase overlap is inherent to the data. Keep this in mind when reading BLEU.

## 4. Vocabulary analysis (Task 1.4, full 1,500 pairs)
| | English | Viga | Southern |
|---|---|---|---|
| Tokens | 10,353 | 9,186 | 9,360 |
| Types | 1,140 | 1,502 | 1,414 |
| Type-token ratio | 0.110 | 0.164 | 0.151 |
| Hapax (% of types) | 40.4 | 54.9 | 52.8 |
| Sentence length mean (median, SD) | 6.90 (7, 1.88) | 6.12 (6, 1.96) | 6.24 (6, 2.02) |
| Length range | 3–14 | 1–13 | 1–15 |
| **OOV rate: val vs train** | 5.0% | 10.8% | 8.9% |
| **OOV rate: test vs train** | 6.7% | 12.0% | 9.5% |

- Both Bikol variants have higher TTR and more hapax types than English, which reflects richer affixation (`ga-`, `ka-`, `pagka-`, `-in-`). This points to a morphology-driven data sparsity problem.
- Test OOV is 10–12% on the Bikol side. Expect untranslated or unknown-token errors to be a major category in Task 4.3.
- **Viga vs Southern overlap:** type Jaccard 0.456. 60.8% of Viga types and 64.6% of Southern types appear in the other dialect. 82.1% of Viga tokens fall in the Southern vocabulary. The dialects are close, but the unshared words are frequent function and content words (`uran` vs `ulan`, `baray` vs `balay`, `ninto` vs `ngonyan`).
- Only ~5% of Bikol types are shared with English, so the corpus is very low in loanword leakage.
- **Not computed:** overlap against Central Bikol or Tagalog reference corpora. No such dataset was provided, and this environment has no network access. Add a reference word list (e.g. an NLLB `bcl_Latn`/`tgl_Latn` sample) and rerun the same type-overlap function.

![Sentence length distribution](sentence_length_distribution.png)

## 5. Caveats for Phase 2
- 1,500 pairs is the minimum of the brief's 1,500–3,000 target, and the domain is narrow (weather). Expect strong in-domain scores and weak generalization. Consider growing the corpus or adding the lexicon as training data.
- The 225-pair test set is small, so report confidence intervals or bootstrap BLEU/chrF++.
- Directions available: Viga↔English, Southern↔English, and Viga↔Southern (dialect-to-dialect).

## Files
`train.csv`, `validation.csv`, `test.csv`: columns `id, english, viga, southern`
`parallel_corpus_clean.csv` (all rows with `split` column), `lexicon_clean.csv`, `stats.json`, `prepare_corpus.py`
