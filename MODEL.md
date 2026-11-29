# Model and Algorithm Notes

## Current system

MediScan-AI's **primary focus is handwritten prescription medicine extraction**. The handwriting word-crop classifier (Phase H1) is implemented and evaluated on synthetic font-rendered data but is disabled by default, so the typed pipeline remains the safe baseline until handwriting is explicitly enabled in `backend/config/handwriting.yaml` + `backend/config/ocr.yaml`. Phase M1 typo/NER models remain as supporting layers for OCR text. No clinical claims are made.

```text
Handwritten prescription image (primary)
  -> OpenCV preprocessing (handwriting mode: denoise + CLAHE, preserve gaps)
  -> handwriting word segmentation + HOG classifier -> medicine names
  -> raw text (canonical medicine names)
  -> entity extraction / fuzzy matching / confidence / verification

Typed prescription image (fallback)
  -> OpenCV preprocessing (threshold / enhanced)
  -> OCR registry (Tesseract / EasyOCR / PaddleOCR / demo)
  -> raw text
  -> pluggable entity extraction (regex by default; spaCy/transformer optional)
  -> repository-backed fuzzy medicine matching
  -> versioned weighted confidence model with explainable breakdown
  -> user verification
  -> optional private persistence for authenticated users
```

No clinical accuracy claims are made. Any reported metric must come from an actual evaluation run on a suitable dataset.

## Image preprocessing

Implemented in `backend/app/services/preprocess.py`:

- resize to a configurable maximum dimension
- grayscale conversion
- denoising
- CLAHE contrast enhancement
- adaptive thresholding and morphological closing (`threshold` mode)
- grayscale CLAHE output for deep-learning OCR engines (`enhanced` mode)
- denoised grayscale CLAHE without closing (`handwriting` mode, preserves word gaps)
- structured stage logging with correlation IDs

Skew correction and text-region cropping are planned but not implemented.

## OCR

Implemented in `backend/app/services/ocr/` with a registry and engine implementations:

- `tesseract`: `pytesseract` when available
- `easyocr` / `paddleocr`: optional heavy engines imported lazily when selected
- `handwriting`: word-crop medicine classifier (Phase H1), enabled via config + trained artifact
- `demo`: synthetic fixture fallback so the app runs without any OCR engine installed
- `OCR_BACKEND=auto`: try engines in `backend/config/ocr.yaml` priority order, then fall back to demo. Use `OCR_BACKEND=handwriting` for handwriting-only scans.

Engine priority, options and fallback live in YAML configuration rather than code.

## Entity extraction

Implemented in `backend/app/services/nlp/` with a pluggable pipeline:

- config-driven regex extraction is the default
- strengths such as `500 mg`
- frequencies such as `twice daily`, `every 6 hours`, `at bedtime`
- durations such as `for 7 days`
- forms such as `tablet`, `capsule`, `inhaler`
- post-processing deduplicates values, expands abbreviations and normalizes units
- optional spaCy and transformer extractors are lazy-loaded and never abort a scan if unavailable

Patterns and extractor order live in `backend/config/patterns.yaml` and `backend/config/nlp.yaml`.

## Medicine matching

Implemented in `backend/app/services/medicines/`:

- repository abstraction with JSON (default) and SQLite backends
- normalization: lowercase, remove punctuation, strip list markers
- RapidFuzz ratio scoring against names, generic names and aliases
- optional phonetic fallback with built-in Soundex or `jellyfish` Metaphone
- strength and form agreement bonuses
- per-entry and global score thresholds from `backend/config/matching.yaml`
- alternative suggestions for user review

## Confidence scoring

Implemented in `backend/app/services/confidence/` as versioned models behind a registry. The baseline blends:

- OCR engine reliability
- text length
- entity completeness
- average medicine match confidence
- penalties for processing warnings

`calculate_breakdown()` returns per-component contributions, the selected model and any fallback reason. This is a heuristic signal, not a calibrated probability. Weights and A/B settings live in `backend/config/confidence.yaml`.

## Evaluation plan

Implemented harnesses:

- `backend/scripts/evaluate.py`: CER/WER and medicine precision/recall/F1 on synthetic text samples
- `backend/scripts/benchmark_ocr.py`: CER/WER per available OCR engine on synthetic images
- `backend/scripts/tune_pipeline.py`: matching threshold sweep and confidence calibration

`GET /api/evaluation` exposes the same synthetic baseline as `scripts/evaluate.py`.

Field-level end-to-end exact match is planned once labeled end-to-end samples exist.

### Synthetic baseline run

Command:

```powershell
cd backend
py scripts/evaluate.py
```

Result from the five synthetic samples in `backend/data/eval_samples.json`:

```json
{
  "sample_count": 5,
  "cer": 0.0124,
  "wer": 0.0736,
  "medicine_precision": 1.0,
  "medicine_recall": 1.0,
  "medicine_f1": 1.0,
  "note": "Synthetic baseline evaluation only. Not a clinical accuracy claim."
}
```

These values describe spelling-corrupted synthetic text, not real prescriptions or clinical performance.

## Handwriting model (Phase H1 — primary focus)

Implemented end to end for **medicine names only**: `scripts/generate_handwriting_data.py`
renders 1440 synthetic word crops (12 catalogue medicines × 120 variants, seed
20261128, 1008/216/216 split) using handwriting-style system fonts, rotation,
noise and blur. `scripts/train_handwriting_matcher.py` fits OpenCV-style HOG
features → logistic regression; `scripts/evaluate_handwriting.py` reports
held-out metrics with the runtime abstention threshold. Artifacts and generated
images live in gitignored `backend/data/models/` and `backend/data/handwriting/`.

Synthetic held-out results:

| Split | Accuracy | Macro P | Macro R | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Train | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Validation | 0.8056 | 0.8018 | 0.8062 | 0.7985 |
| Test | 0.8009 | 0.7970 | 0.8029 | 0.7960 |

With the default runtime `min_score: 0.35`, `evaluate_handwriting.py --split test`
reports accuracy 0.7870, precision 0.9710, recall 0.9306, F1 0.9504 and 9/216
abstentions. These numbers are synthetic only — fonts are not real pen
handwriting, and the vocabulary is closed to the 12 catalogue medicines.

The configured runtime artifact is instead trained on the real `RxHand Original`
word dataset: 5,578 labelled `128x128` word images with a CSV of transcribed
text. `scripts/prepare_rxhand_dataset.py` normalises case and creates stratified
splits. A 115-class model overfit (test F1 0.4834), so the configured model uses
42 labels with at least 20 examples each (1493/292/292). Raw classifier test
accuracy is 0.7603 with macro F1 0.7177; at the validation-selected
`min_score: 0.30`, precision is 0.9240, recall 0.8322, F1 0.8757 and 29/292
samples abstain. This is real handwriting but a closed 42-word vocabulary, not
clinical validation.

Runtime path: `preprocess(mode="handwriting")` → `segment_words()` →
`HandwritingMedicineClassifier` → `medicine: <predicted word>` via
`candidate_prefix` → regex medicine candidate → the existing fuzzy matching,
confidence and verification stages. This lets brand words such as `napa` reach
the fuzzy matcher, which maps them to `Paracetamol`. Flags and parameters live
in `backend/config/handwriting.yaml` and `backend/config/ocr.yaml`; restart after
editing. Missing artifacts fail safe with `handwriting-unavailable`, and
`/api/model-info` exposes `trained_models.handwriting_medicine`.

Commands and real-data guidance: `plan/handwriting-plan.md`. The RxHand folder
is gitignored; keep real prescriptions outside version control.

## Trained models (Phase M1 — supporting)

Two optional models are implemented with reproducible synthetic datasets, fixed
train/validation/test splits, versioned artifacts and measured metrics. See
`plan/ml-model-status.md` for the full protocol and measured results.

- `medicine-corrector`: char n-gram TF-IDF + logistic regression, trained on 288 synthetic
  catalogue spelling variants (202/43/43 split). Test accuracy/F1 = 1.0000 on synthetic data.
- `prescription-ner`: spaCy blank-English NER, trained on 1200 synthetic template lines
  (840/180/180 split). Test exact-span F1 = 1.0000 on synthetic data.

Both are disabled by default (`backend/config/model.yaml`). The corrector only boosts
catalogue-backed fuzzy scores; the NER extractor is merged into the NLP pipeline when
enabled. Missing artifacts or optional packages cause a safe fallback to the baseline.
Artifacts and generated datasets are gitignored; regenerate with:

```powershell
cd backend
python scripts/generate_model_data.py
python scripts/train_medicine_corrector.py
python scripts/train_ner.py
```

`GET /api/model-info` reports their versions, status and held-out metrics. The frontend
shows this in a model-status panel. The perfect scores reflect a closed synthetic
vocabulary, **not clinical performance**.

To measure these pipelines on your own labelled data, see `plan/custom-data-testing.md`
(OCR images, text/medicines, typo labels and NER spans). Keep real prescriptions outside
the repository.

## ML/DL roadmap

Service optimization Phases 1–5 are implemented: protocols, structured logging, multi-backend OCR, repository-backed medicine matching, pluggable NLP, confidence model registry and telemetry. See `plan/services-optimization.md` and the phase status reports.

Experiments, in order:

1. **Primary (Phase H1, done on synthetic data):** handwriting word-crop classifier; see `plan/handwriting-plan.md` for results and gaps.
2. Collect real consented, de-identified handwritten word images outside the repo and re-train; compare against the synthetic baseline.
3. Add unseen-name/unseen-font splits to measure generalisation.
4. Explore full-line CRNN/TrOCR once PyTorch and a suitable labelled dataset exist.
5. Extend handwriting labels to strength/frequency/duration spans.
6. Typed-pipeline experiments remain: compare Tesseract/EasyOCR/PaddleOCR with `benchmark_ocr.py`, measure preprocessing impact, and keep Phase M1 typo/NER models as supporting layers.

Model artifacts remain gitignored and are only enabled after measured results exist. No
accuracy claim may be made outside the defined synthetic splits.
