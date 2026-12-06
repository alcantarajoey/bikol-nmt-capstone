# Low-Resource NMT for Northern (Viga) & Southern Catanduanes Bikol

Fine-tunes `facebook/nllb-200-distilled-600M` with LoRA on a 1,500-sentence weather-domain parallel corpus
(English / Viga / Southern Bikol-Baras), serves it through FastAPI, and provides a Bootstrap web UI.

## Project status (read this first)
| Phase | Code | Run / verified |
|---|---|---|
| 1. Corpus (clean, split, vocab analysis) | `prepare_corpus.py` | Done. Outputs in `data/processed/`, report in `results/phase1_corpus_report.md`. |
| 2. LoRA fine-tuning | `train.py`, `export_model.py` | Completed through 20 epochs on a Colab Tesla T4; best validation checkpoint was epoch 18 (loss 1.0925). Adapter weights are not included in this repository or the supplied ZIP. A fresh checkout needs a trained or separately provided adapter for real-model inference. |
| 3. API + web UI | `main.py`, `static/index.html`, `bikol_nmt/db.py` | Real-model API request and UI copy/feedback flows were tested. One local CPU request took 8.378 s; this is separate from the Colab benchmark. |
| 4. Evaluation | `evaluate.py`, `latency_benchmark.py`, `error_analysis.py` | Completed for English→Viga and English→Southern only (225 test examples each). A reviewed file now supplies categories and notes for all 40 error examples; speaker-check status is marked for 18 and unmarked for 22. |

The evaluation reports BLEU, chrF++, and TER in `results/benchmark_table.md`. Colab GPU latency means were 155.2–210.0 ms across the measured input-length buckets (20 samples per bucket). These results are specific to the recorded weather-domain test set and hardware.

The project team reports that English sentences were generated with Claude, Viga translations were contributed by two Viga residents, and Southern translations were produced by team members. Permission to reuse and share contributor translations is not documented in this repository; confirm it before redistribution.

The reported real-model runs used adapter weights that are not part of this public snapshot. The training notebook and scripts can generate `outputs/run1/adapter/`; commands that serve or evaluate the real model require that directory (or `ADAPTER_DIR` to point to another valid adapter).

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                                             # model-free tests

# UI/API without a model
MOCK_MODE=1 uvicorn main:app --reload --port 8000     # Windows PowerShell: $env:MOCK_MODE="1"; uvicorn main:app --reload
# open http://127.0.0.1:8000
```

## Pipeline
```bash
# Phase 1 (already done; reproduces data/processed from the original Excel file)
python prepare_corpus.py data/raw/Weather_1.xlsx data/processed

# Phase 2: train on a Colab T4 (see notebooks/colab_train_eval.ipynb)
python train.py --output_dir outputs/run1             # → outputs/run1/adapter, results/loss_curves.png
python export_model.py --adapter_dir outputs/run1/adapter --out_dir outputs/run1/merged   # optional

# Phase 4: evaluation (the archived final evaluation is English→Viga and English→Southern)
python evaluate.py --adapter_dir outputs/run1/adapter --bootstrap 200   # results/benchmark_table.md
python latency_benchmark.py --adapter_dir outputs/run1/adapter           # results/latency_table.md
python error_analysis.py --predictions results/predictions_lora.csv --n 40   # results/error_analysis.csv

# Phase 3: serve the trained model (requires adapter weights; not included in this repository)
ADAPTER_DIR=outputs/run1/adapter uvicorn main:app --port 8000
```

## Design decisions
- **Language tokens.** NLLB-200 has no Catanduanes Bikol token, so both dialects use the Tagalog token (`tgl_Latn`), which is the closest supported language. The Excel's Viga and Southern Bikol (Baras) columns remain distinct. Source dialects are identified with `<from_viga>` / `<from_south>` tags, and target dialects with `<2viga>` / `<2south>`. The zero-shot baseline gets no tags.
- **Directions.** Six directions are trained jointly: {Viga, Southern}↔English and Viga↔Southern. Narrow with `--directions "bcl_North:eng_Latn,eng_Latn:bcl_North"`. Pairs with identical Viga/Southern text are skipped for the dialect-to-dialect directions in training and evaluation.
- **LoRA.** r=16, α=32, dropout 0.05, lr 3e-4, AdamW, linear decay with 6% warmup, 20 epochs, `q_proj`/`v_proj`. Best checkpoint selected by validation loss, with early stopping (patience 5).
- **Confidence score.** `exp(mean token log-probability)` of the generated translation. It is a model-certainty proxy, not a calibrated probability of correctness.
- **Evaluation directions.** Training used six language directions; the archived final evaluation covered English→Viga and English→Southern only.
- **Latency.** The Colab benchmark used a Tesla T4 GPU and one beam. A separate local CPU UI request took 8.378 s, so do not present the GPU figures as local CPU latency or claim the local target was met.

## API
`POST /api/v1/translate`
```json
{"source_text": "We covered the open window before the rain reached the house.", "source_lang": "eng_Latn", "target_lang": "bcl_North"}
```
Observed real-model response on the local CPU: `{"status":"success","translated_text":"Tinarpuran namo yung bukas na bintana bago mag abot sa baray yung uran.","confidence_score":0.73,"inference_latency_ms":8378,"translation_available":true}`. This translation has not been reviewed by a fluent speaker.

Language codes: `eng_Latn`, `bcl_North` (Viga), `bcl_South` (Baras). Also: `POST /api/v1/feedback`, `GET /api/v1/languages`, `GET /api/v1/health`, interactive docs at `/docs`.

Feedback is stored in SQLite (`feedback.db`). Export corrected rows for retraining with `python -m bikol_nmt.db export feedback_for_retraining.csv`.

## Known limitations
- 1,500 pairs, weather domain only: expect good in-domain scores and weak generalisation.
- The test set is small (225 pairs) and template-like, so near-duplicate phrasing between train and test can inflate BLEU. Report bootstrap CIs (`--bootstrap`).
- `results/error_analysis.csv` preserves the original automatic labels. `results/error_analysis_reviewed.csv` and `results/error_analysis_reviewed_summary.md` contain the supplied manual categories and notes: 5 untranslated-token, 5 morphological, 1 word-order, 24 other, and 5 acceptable-variant cases. The review workbook marks `speaker_check=Yes` on 18 rows; 22 are unmarked, so do not treat all examples as speaker-confirmed.
- Overlap with Central Bikol/Tagalog corpora (Task 1.4) is not computed because no reference corpus was provided.

## Layout
```
prepare_corpus.py  train.py  evaluate.py  latency_benchmark.py  error_analysis.py  export_model.py  main.py
bikol_nmt/   common.py (languages, data helpers) · translator.py (inference) · db.py (feedback SQLite)
static/index.html   data/raw|processed   results/   notebooks/colab_train_eval.ipynb   tests/
```

`notebooks/colab_train_eval_legacy.ipynb` preserves the earlier notebook that had an execution-order error; use `colab_train_eval.ipynb` for the working Colab workflow.
