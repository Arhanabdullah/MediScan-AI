# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

MediScan-AI is an educational/research project for prescription digitization and medicine extraction using ML, DL, CV, OCR, and NLP. Its **primary focus is handwritten prescriptions**: image preprocessing → handwriting medicine recognition (HOG word-crop classifier by default, optional transfer-learning CNN) → entity extraction → fuzzy medicine matching → confidence scoring → user verification. An optional vision-LLM OCR engine can transcribe full handwritten images; it is off by default because hosted providers receive the image. Typed OCR (Tesseract/EasyOCR/PaddleOCR/demo) remains as a fallback and comparison baseline.

**Tech Stack:**
- Backend: FastAPI (Python), OpenCV, Tesseract/EasyOCR/PaddleOCR, RapidFuzz, scikit-learn, spaCy, pytest; optional PyTorch/torchvision (CNN) and OpenAI-compatible/Ollama vision LLMs
- Frontend: React 18 + Vite, ESLint
- Database: SQLAlchemy persistence with SQLite by default and PostgreSQL via `DATABASE_URL`; medicine catalogue in JSON (default) or SQLite (opt-in); anonymous scans remain in memory

---

## Commands

### Backend
```bash
cd backend
pip install -r requirements.txt

# Run server (from backend/)
uvicorn app.main:app --reload --port 8000

# Run tests
pytest
pytest tests/test_api.py -v

# Scan your own image from the terminal (no server needed)
python scripts/scan_image.py "C:\path\to\image.png" --summary
python scripts/scan_image.py "C:\path\to\image.png" --text-only
python scripts/scan_image.py "C:\path\to\image.png" --output "$env:TEMP\scan.json"

# Handwriting-first model (primary focus)
python scripts/generate_handwriting_data.py   # optional synthetic words -> data/handwriting/
python scripts/train_handwriting_matcher.py   # HOG + logistic regression -> data/models/
python scripts/evaluate_handwriting.py --split test
# Real RxHand dataset: root/RxHand Original/ is gitignored; build a manifest, then train
python scripts/prepare_rxhand_dataset.py --csv "../RxHand Original/Prescription_Labels.csv" --images "../RxHand Original/RxHand-Handwritten Prescription Word Image Dataset" --output "data/handwriting/rxhand_manifest_min20.json" --min-count 20 --seed 42
python scripts/train_handwriting_matcher.py --data data/handwriting/rxhand_manifest_min20.json --artifact data/models/handwriting_rxhand42.joblib --metadata data/models/handwriting_rxhand42.json --seed 42
python scripts/evaluate_handwriting.py --data data/handwriting/rxhand_manifest_min20.json --artifact data/models/handwriting_rxhand42.joblib --split test --min-score 0.30
# Enable in config/handwriting.yaml + config/ocr.yaml, set OCR_BACKEND=handwriting, restart

# Optional Phase H2 transfer-learning CNN (need requirements-vision.txt)
pip install -r requirements-vision.txt
python scripts/train_handwriting_cnn.py --data data/handwriting/rxhand_manifest_min20.json --arch resnet18 --device auto --seed 42 --note "RxHand word crops only; not a clinical claim."
python scripts/evaluate_handwriting.py --data data/handwriting/rxhand_manifest_min20.json --artifact data/models/handwriting_cnn.pt --split test --min-score 0.30
# Then set classifier.type: torchvision_cnn in config/handwriting.yaml and restart

# Optional Phase H2 vision-LLM OCR engine (off by default)
# Set VISION_LLM_API_KEY in .env, enable engines.vision_llm in config/ocr.yaml,
# then run with OCR_BACKEND=vision_llm. Hosted providers receive the image.
python scripts/benchmark_ocr.py --engines tesseract,vision_llm --data "path\to\labelled.json" --no-save

# Model-optimization harnesses (measured on synthetic fixtures only)
python scripts/make_fixtures.py        # regenerate synthetic OCR images
python scripts/benchmark_ocr.py        # CER/WER per available OCR engine
python scripts/tune_pipeline.py        # fuzzy-match sweep + confidence MAE
python scripts/evaluate.py             # CER/WER + medicine P/R/F1 on synthetic text

# Phase M1 trained models (synthetic data only; artifacts are gitignored)
python scripts/generate_model_data.py      # deterministic train/validation/test splits
python scripts/train_medicine_corrector.py # char n-gram classifier -> data/models/
python scripts/train_ner.py                # spaCy NER -> data/models/

# Medicine catalogue admin CLI (JSON source stays authoritative)
python -m scripts.manage_medicines validate
python -m scripts.manage_medicines stats
python -m scripts.manage_medicines migrate --dry-run
python -m scripts.manage_medicines migrate     # JSON -> SQLite
python -m scripts.manage_medicines import data/extra.csv
python -m scripts.manage_medicines export data/snapshot.json
```

Reports are written to `backend/reports/` (gitignored) unless `--no-save` is used.

### Frontend
```bash
cd frontend
npm install

# Dev server
npm run dev

# Build
npm run build

# Preview build
npm run preview

# Lint
npm run lint
```

### Docker
```powershell
docker compose up --build
```

### Environment Variables
- Backend: Copy `.env.example` to `.env` (OCR_BACKEND=auto|tesseract|easyocr|paddleocr|demo|handwriting|vision_llm, TESSERACT_CMD, VISION_LLM_PROVIDER, VISION_LLM_API_KEY, VISION_LLM_MODEL, VISION_LLM_API_BASE, MEDICINE_REPO=json|sqlite, MEDICINE_DB_PATH, MEDICINE_SQLITE_PATH, CONFIDENCE_WEIGHTS, CONFIDENCE_WEIGHTS_V2, MEDISCAN_LOG_LEVEL, DATABASE_URL, JWT_SECRET_KEY, JWT_EXPIRE_MINUTES, UPLOAD_DIR, etc.). `app/config.py` loads `.env` automatically; real environment variables take precedence. Never commit vision-LLM API keys.
- Frontend: Copy `.env.example` to `.env` (VITE_API_URL)

---

## Architecture

### Backend Structure (`backend/`)
```
app/
  main.py          # FastAPI routes: scan, verify, health, auth, history, result detail/delete, model info, evaluation, metrics
  auth.py          # JWT dependencies (required/optional user)
  db.py            # SQLAlchemy engine/session factory
  models.py        # User, Prescription, DetectedMedicine tables
  config.py        # Settings: env vars + YAML loaders
  schemas.py       # Pydantic models for requests/responses
  services/
    handwriting/   # Word segmentation for handwritten medicine crops
      segmentation.py # Morphological letter joining + contour crop ordering
    protocols.py   # Typed contracts (NamedTuple results + Protocol interfaces)
    logging.py     # JSON pipeline logs + correlation IDs + stage metrics
    telemetry.py   # In-process counters/histograms + Prometheus exporter
    preprocess.py  # OpenCV: resize, denoise, CLAHE; 'threshold' / 'enhanced' modes
    ocr/           # Registry + handwriting / vision_llm / tesseract / easyocr / paddleocr / demo engines
    nlp/           # Pluggable extractor pipeline
      base.py              # Shared helpers + extractor contract
      regex_extractor.py   # Config-driven regex (default), custom entity types
      spacy_extractor.py   # Optional spaCy NER (lazy import)
      transformer_extractor.py # Optional HF token classification (lazy import)
      pipeline.py          # Fallback/merge chaining + extractor registry
      postprocess.py       # Dedupe, unit normalization, optional catalogue check
    medicines/     # Repository pattern + validation + fuzzy matching
      repository.py    # MedicineRepository protocol
      json_repo.py     # JSON backend (default, hot-reload)
      sql_repo.py      # SQLite backend (opt-in, PostgreSQL-ready interface)
      models.py        # Pydantic Medicine model
      validation.py    # Duplicate/missing-field checks
      matcher.py       # RapidFuzz + phonetic + strength/form-aware scoring
      loader.py        # JSON/CSV import + JSON export
      provider.py      # Backend selection + singleton access
    confidence/    # Versioned models + registry/A-B + explainable breakdown
      base.py              # Shared weighted formula + ComponentScore metadata
      weighted.py          # Fixed dynamic/default weighted models
      registry.py          # Model registry, deterministic A/B, safety fallback
      __init__.py          # calculate_breakdown / calculate_confidence facades
    ml/            # Optional trained-model inference (lazy loading + status)
      handwriting_classifier.py # .joblib/.pt dispatcher + probability threshold
      handwriting_cnn.py        # lazy torchvision transfer-learning inference
      handwriting_features.py   # HOG descriptor + sklearn transformer
      medicine_corrector.py  # sklearn pipeline wrapper with confidence threshold
      status.py              # public model-info view of all trained models
    security.py    # bcrypt password hashing + JWT encode/decode
    evaluation.py  # CER/WER + medicine precision/recall/F1
  data/medicines.json
  data/eval_samples.json  # synthetic text samples for scripts/evaluate.py
  data/model/             # generated synthetic training splits (gitignored)
  data/models/            # trained artifacts + metrics cards (gitignored)
config/
  patterns.yaml   # Regexes, labels, skip prefixes, entity confidence hints
  nlp.yaml        # Extractor order/strategy, custom entity keys, post-processing
  ocr.yaml        # Engine priority/options/fallback (handwriting + optional vision_llm)
  handwriting.yaml # Master flag, HOG/CNN classifier selection, generator/segmentation paths
  confidence.yaml # Weights, penalties, per-engine OCR scores, model registry/A-B
  matching.yaml   # Fuzzy-match thresholds, phonetic and bonus weights
  medicines.yaml  # Repository backend, SQLite path, validation flags
  model.yaml      # Phase M1 flags, artifact paths, splits, thresholds
  loader.py       # Cached, validated YAML loading
scripts/
  make_fixtures.py     # Synthetic prescription images (no PHI)
  benchmark_ocr.py     # CER/WER comparison per engine
  tune_pipeline.py     # Matching sweep + confidence calibration
  manage_medicines.py  # validate / stats / migrate / import / export CLI
  scan_image.py        # scan one local image via TestClient, no server needed
  evaluate.py          # CER/WER + medicine P/R/F1 on synthetic text samples
  generate_handwriting_data.py # optional synthetic handwriting words -> data/handwriting/
  prepare_rxhand_dataset.py   # real CSV + word images -> stratified manifest
  train_handwriting_matcher.py # HOG + logistic regression -> data/models/
  train_handwriting_cnn.py     # optional torchvision fine-tune -> data/models/*.pt
  evaluate_handwriting.py     # held-out .joblib/.pt handwriting metrics
  generate_model_data.py      # deterministic synthetic train/val/test splits
  train_medicine_corrector.py # char n-gram classifier training + metrics card
  train_ner.py                # spaCy NER training + metrics card
tests/
  test_api.py        # API integration tests (TestClient, demo OCR)
  test_services.py   # Unit tests for protocols, registry, config, metrics
  test_medicines.py  # Repository, validation, loader, matcher and CLI tests
  test_nlp.py        # Extractor pipeline, strategies and post-processing tests
  test_confidence_models.py # Model registry, A/B safety, telemetry + metrics endpoint tests
  test_models.py     # Phase M1 datasets, corrector, NER wiring and model-info tests
  test_handwriting.py # Phase H1 config, HOG, segmentation, training and OCR wiring tests
  test_vision_models.py # Phase H2 CNN dispatch + vision-LLM engine safety tests
  fixtures/          # Synthetic demo text, OCR images, matching/confidence labels
```

### Frontend Structure (`frontend/src/`)
```
main.jsx         # Entry point
App.jsx          # State, handlers (scan, verify, update), layout
components/
  UploadPanel.jsx    # File input, camera, drag-drop, preview, analyze button
  ResultsPanel.jsx   # Raw text, entities, medicine cards, confidence badges, verify
  ConfidenceBadge.jsx# Colored confidence indicator
  Header.jsx         # App title
  Disclaimer.jsx     # Medical disclaimer
  AuthPanel.jsx      # Register/login/sign-out
  HistoryPanel.jsx   # Private saved scans: open/delete
  ModelPanel.jsx     # Trained-model status and held-out metrics from /api/model-info
services/
  api.js        # fetch wrappers with JWT handling for scan/verify/auth/history
styles.css      # Global styles
```

### Pipeline Flow
1. **Upload** → `POST /api/scan` with image file
2. **Preprocess** → resize, denoise, CLAHE; `threshold` for Tesseract, `enhanced` for DL engines, `handwriting` to preserve word gaps
3. **Handwriting/OCR** → registry selects the handwriting word classifier when `OCR_BACKEND=handwriting` (segments crops → HOG or optional CNN → medicine candidates), the optional vision-LLM engine when explicitly selected, otherwise Tesseract / EasyOCR / PaddleOCR (or demo fallback); each stage is logged with a correlation ID
4. **Entity Extraction** → pluggable pipeline (`config/nlp.yaml`): regex by default, optional spaCy/transformer fallback; post-processing deduplicates and normalises units
5. **Medicine Matching** → repository-backed (JSON or SQLite), cached normalisation + RapidFuzz/phonetic scoring; tuning knobs in `config/matching.yaml`
6. **Confidence** → versioned model registry selects an explainable weighted model (`config/confidence.yaml`, A/B optional); breakdown + model choice logged with correlation ID, metrics recorded
7. **Response** → Structured JSON with scan_id, entities, medicines, confidence, disclaimer, `X-Correlation-ID` header
8. **Verify** → `POST /api/verify` with user-confirmed medicines → returns final result
9. **Persist (optional)** → authenticated scans, detected medicines and private images are stored through SQLAlchemy; history/result/delete are protected by JWT

---

## Key Implementation Details

### OCR Backend Selection
Set `OCR_BACKEND` in backend `.env`:
- `auto` (default): try engines in `config/ocr.yaml` priority order, then the fallback engine
- `tesseract`: require Tesseract (returns `tesseract-unavailable` if missing)
- `easyocr` / `paddleocr`: optional heavy engines, imported lazily only when selected
- `demo`: always use the synthetic fixture at `tests/fixtures/demo_prescription.txt`
- `handwriting`: word-crop classifier for medicine names from handwriting images; requires `handwriting.enabled: true` in `config/handwriting.yaml`, `ocr.yaml` engine enabled, trained artifact, and explicit `OCR_BACKEND=handwriting` for handwriting-only scans (auto mode may mix preprocessing with fallback engines). `classifier.type` selects HOG `.joblib` or optional `torchvision_cnn` `.pt`.
- `vision_llm`: optional full-image transcription through an OpenAI-compatible endpoint or local Ollama; requires `engines.vision_llm.enabled: true`, a configured model and (for hosted providers) `VISION_LLM_API_KEY`. It stays off by default because hosted providers receive the image.

Use `python scripts/benchmark_ocr.py --engines tesseract,demo,easyocr,vision_llm` to compare CER/WER once engines are installed and labelled images exist.

### Handwriting-First Model (Phase H1)
- **Synthetic data**: `scripts/generate_handwriting_data.py` renders 1440 word crops (12 catalogue medicines × 120 variants) with handwriting-style fonts; seed `20261128`, 1008/216/216 split.
- **Real data**: root `RxHand Original/` contains 5,578 labelled `128x128` word images and `Prescription_Labels.csv`; the folder is gitignored. `scripts/prepare_rxhand_dataset.py` lowercases labels, drops rare classes and writes stratified splits. The configured model uses 42 labels with ≥20 images: 1493/292/292 train/validation/test.
- **Training**: `scripts/train_handwriting_matcher.py` fits `HOGFeatureExtractor` → `LogisticRegression` and writes gitignored artifacts/metrics cards. Synthetic test F1 0.7960; RxHand 42-class test accuracy 0.7603, macro F1 0.7177 before abstention.
- **Evaluation**: `scripts/evaluate_handwriting.py --min-score 0.30` on the RxHand test split gives accuracy 0.7226, precision 0.9240, recall 0.8322, F1 0.8757, 29/292 abstentions. Use `--note` so reports state the real-data provenance.
- **Runtime**: `preprocess(mode="handwriting")` keeps denoised CLAHE grayscale; `segment_words()` finds crops; `HandwritingEngine` emits `medicine: <predicted word>` via `candidate_prefix`; regex treats it as a medicine candidate and fuzzy matching maps brand words to the catalogue (verified `napa` → `Paracetamol`, `omeprazole` → `Omeprazole`).
- **Activation**: config points at `data/models/handwriting_rxhand42.joblib`; set `handwriting.enabled: true` in `config/handwriting.yaml`, enable `ocr.yaml` handwriting engine, set `OCR_BACKEND=handwriting`, and restart. Missing/disabled artifacts fail safe with `handwriting-unavailable`.
- **Status**: `/api/model-info` includes `trained_models.handwriting_medicine`; the React `ModelPanel` shows it.
- **No clinical claim**: the RxHand model is a closed 42-word vocabulary; real prescriptions beyond those labels are not recognised. See `plan/handwriting-plan.md`.

### Optional Deep Models (Phase H2)
- **Transfer-learning CNN**: `scripts/train_handwriting_cnn.py` fine-tunes torchvision ResNet/MobileNet/EfficientNet on the same word-crop manifest. It writes `data/models/handwriting_cnn.pt` and `handwriting_cnn.json` (both gitignored). Select it with `classifier.type: torchvision_cnn` in `config/handwriting.yaml`; `fallback_to_hog: true` keeps the HOG artifact as a safe fallback. The API, OCR engine and `scripts/evaluate_handwriting.py` accept `.joblib` or `.pt` transparently.
- **CNN dependency isolation**: torch/torchvision live in `requirements-vision.txt`, not the default `requirements.txt`. Lazy imports mean the API and tests boot without them; missing torch returns no CNN and logs a warning.
- **Vision LLM**: `app/services/ocr/vision_llm.py` implements an OCR engine for full images using an OpenAI-compatible endpoint or local Ollama. Output is plain text that feeds the existing extraction/matching/confidence/verification stages. It is registered as `vision_llm`, disabled by default, and reads `VISION_LLM_API_KEY` from the environment only.
- **Privacy**: hosted vision providers receive the prescription image. Do not enable with PHI without consent/agreement; never log images or keys; keep user verification mandatory.
- **Enablement gate**: no CNN or VLM default may change until both are measured against the HOG/Tesseract baselines on the same held-out data. See `plan/transfer-learning-and-vlm.md`.
- **Status**: `/api/model-info` reports `vision_llm` and the active handwriting classifier type/architecture.

### NLP Pipeline
- `extract_entities(text)` is the stable facade; it delegates to a cached `ExtractorPipeline`.
- `config/nlp.yaml` controls `extractors` order, `strategy` (`fallback` | `merge`), `entity_keys` (regex name → entity key), and post-processing flags/aliases.
- Regex is the default extractor. `spacy` and `transformer` are optional, lazily imported, and skipped when the library/model is absent; a failing extractor never aborts the scan.
- Add a custom entity type by adding a regex in `config/patterns.yaml`, an `entity_labels` entry, and an `entity_keys` entry in `config/nlp.yaml` — no code change needed.
- Custom extractors can be registered with `register_extractor(name, factory)` and injected with `set_pipeline(pipeline)`.
- Post-processing deduplicates values, expands abbreviations (`bd` → `twice daily`), canonicalises units (`500mg` → `500 mg`) and plural forms; `validate_medicine_names` is off by default because it would filter out OCR typos.

### Medicine Matching Logic
1. Normalize input (cached; lowercase, remove punctuation, bullets); the repository vocabulary is normalized once
2. Score against pre-normalised names / generics / aliases using RapidFuzz ratio
3. Optional phonetic fallback (Metaphone via `jellyfish`, otherwise built-in Soundex) blended with `phonetic_weight` (default 0.2)
4. Add `strength_bonus` (0.05) and `form_bonus` (0.02) when both agree with the DB entry
5. Confidence = `base_confidence` + `score_scale` × match_score, capped; `min_score` applies globally and per medicine
6. All thresholds live in `config/matching.yaml`; sweep them with `scripts/tune_pipeline.py`

### Medicine Repository
- `MedicineRepository` protocol with `all()`, `get(id)`, `count()`, `reload()`, `source`
- `JsonMedicineRepository` (default): validates on load and reads the file on every access when `hot_reload=true`
- `SqlMedicineRepository` (opt-in): stdlib `sqlite3`, parameterised queries, `replace_all()` for migration; same interface works for a future PostgreSQL backend
- Select with `MEDICINE_REPO=sqlite` + `MEDICINE_SQLITE_PATH`, or `repository.backend` in `config/medicines.yaml`
- Validation: required `id`/`name`, alias parsing (`|` or list), duplicate detection by name+strength+form, optional `require_generic_name`
- Both NLP known-name lookup and matching read the active repository, so switching backend needs no code change
- Generate/migrate the database with `python -m scripts.manage_medicines migrate` (the source JSON is never overwritten)

### Confidence Calculation
```
weights.ocr_engine       × OCR score (config/confidence.yaml, default tesseract=0.95, demo=0.55)
+ weights.text_length    × min(1, text_len / text_length_reference)
+ weights.entity_coverage × (non-empty entity categories / total categories)
+ weights.medicine_match  × avg(medicine.confidence)
- penalties.per_warning  × warning_count
```
`calculate_breakdown()` returns the individual components for logging/debugging,
plus `component_scores` (value, weight, contribution) and the selected model in `metadata`.
Weights can be overridden at runtime with the `CONFIDENCE_WEIGHTS` JSON env var
(`CONFIDENCE_WEIGHTS_V2` overrides the A/B variant).

### Confidence Models & Telemetry
- `app/services/confidence/` holds versioned models. The default `weighted-v1` reads settings on every call, so `scripts/tune_pipeline.py` still measures the live weights. `weighted-v2` is a fixed config variant (disabled until A/B is enabled).
- `config/confidence.yaml` defines `models.default`, `models.fallback`, `models.variants` and deterministic `models.ab` bucketing (SHA-256 of the request correlation ID, so the same scan always selects the same variant). A/B is **off** by default; current scores are unchanged.
- If a variant fails or deviates from the default by more than `models.ab.max_delta`, the registry falls back to the default and records the reason. Model choice and fallback are logged and counted.
- New models can be added with `register_model(model)` or by building/injecting a `ConfidenceRegistry` with `set_registry(registry)`.
- `app/services/telemetry.py` records stage durations/errors (`log_stage`), scan counts, OCR engine labels, confidence histograms and model selections. Labels never contain raw text, filenames or patient data.
- `GET /api/metrics` returns Prometheus text; `GET /api/metrics?format=json` returns a snapshot. `GET /api/confidence/models` lists registered models and A/B status. Metrics are in-process and lost on restart.

### Phase M1 Trained Models
- `config/model.yaml` is the single source of truth for flags, paths, thresholds and training parameters. Both `medicine_corrector.enabled` and `ner.enabled` are **false** by default so the baseline pipeline and API contract are unchanged.
- `scripts/generate_model_data.py` deterministically builds 288 typo samples and 1200 NER lines with 70/15/15 train/validation/test splits from the medicine catalogue. Generated data and artifacts (`backend/data/model/`, `backend/data/models/`) are gitignored.
- `scripts/train_medicine_corrector.py` trains char n-gram TF-IDF + logistic regression and writes `medicine_corrector.joblib` plus a metrics card. `scripts/train_ner.py` trains a spaCy blank-English NER and writes `prescription_ner/` plus a metrics card. Test metrics were measured on synthetic held-out splits only (see `plan/ml-model-status.md`); they are not clinical claims.
- `app/services/ml/medicine_corrector.py` lazily loads the artifact only when enabled; a low-probability prediction or any load error falls back to fuzzy matching. The matcher blends a model suggestion only when the suggested name exists in the active repository, never replacing the fuzzy result.
- `app/services/nlp/trained_ner_extractor.py` is appended when `ner.enabled=true`; the strategy becomes `merge` so regex cannot shadow it. Missing spaCy/model files are logged and skipped.
- `GET /api/model-info` includes `trained_models` with version, enabled/available flags, method, metrics and synthetic-data notes. The React `ModelPanel` displays this status; the disclaimer remains visible.
- `scripts/evaluate.py` accepts `--data` for custom OCR-text samples and `--output` for a report; the bundled synthetic default is unchanged. Full custom-data workflows are documented in `plan/custom-data-testing.md` (keep real prescriptions outside the repo).

### Storage
- Anonymous scans use the in-memory `SCANS` / `VERIFICATIONS` dicts and disappear on restart.
- Authenticated scans are persisted in SQLAlchemy tables (`users`, `prescriptions`, `detected_medicines`) with private per-user image files under `UPLOAD_DIR`; no public image URLs exist.
- `DATABASE_URL` defaults to SQLite and accepts a PostgreSQL connection string.

### CORS
Configured for `http://localhost:5173`, `http://127.0.0.1:5173`, `http://localhost:3000`, `http://127.0.0.1:3000` via `CORS_ORIGINS` env var.

---

## Development Notes

### Current Stage
Based on the 10-week plan in README, Levels 1–3 and 5–10 are implemented, plus a Level 4 evaluation harness. Plan Phases 1–5 (foundation/abstraction, multi-backend OCR, medicine DB/matching, pluggable NLP, confidence models + telemetry) remain implemented; see `plan/phase1-2-status.md`, `plan/phase3-status.md`, `plan/phase4-status.md` and `plan/phase5-status.md` for scope, necessity checks and measured optimization results. **Phase H1 is the primary track:** a handwriting-first word-crop medicine classifier with synthetic font-rendered data, real RxHand word data, fixed splits, artifact and measured metrics; committed config enables the handwriting path, but the gitignored artifact must be trained locally. **Phase H2 adds optional deep backends:** a torchvision transfer-learning word classifier (`.pt`, HOG fallback) and a vision-LLM OCR engine (off by default, privacy-gated). The CNN has a local, gitignored smoke measurement only; the vision-LLM path remains unmeasured, so defaults stay conservative. See `plan/handwriting-plan.md` and `plan/transfer-learning-and-vlm.md`; Phase M1 remains as supporting OCR-text models in `plan/ml-model-status.md` and `MODEL.md`.

### Agent progress checklist

- [x] Model/algorithm documentation (`MODEL.md`) and CER/WER + medicine precision/recall/F1 harness.
- [x] SQLAlchemy persistence with SQLite default and PostgreSQL-compatible `DATABASE_URL`.
- [x] Registration, login, JWT auth, private image storage, history, result detail and delete endpoints.
- [x] Auth and private history wired into React.
- [x] Docker Compose, Dockerfiles, nginx proxy and GitHub Actions CI.
- [x] Expanded tests for auth, history, model info, evaluation metrics, and remote service architecture.
- [x] Phase M1 synthetic trained models (medicine typo classifier + spaCy NER), data splits, artifacts, optional runtime flags and frontend model-status panel.
- [x] Phase H1 handwriting-first word-crop classifier: synthetic handwriting generation, HOG classifier, OCR engine/preprocessing wiring, evaluation harness, API/frontend status and CI smoke test.
- [x] RxHand real handwritten word dataset ingestion, 42-class model training, validation-selected threshold, held-out evaluation and candidate-prefix matching.
- [x] Phase H2 optional transfer-learning CNN training/inference wiring, `.joblib`/`.pt` dispatch, safe HOG fallback and evaluation support.
- [x] Phase H2 optional vision-LLM OCR engine, OpenAI-compatible + Ollama providers, secret-free status and privacy-gated config.

Still out of scope: full-line CRNN/TrOCR handwriting OCR, strength/frequency/duration extraction directly from handwriting pixels, a de-identified end-to-end prescription dataset with writer-level splits, and clinical accuracy claims. The RxHand word model is trained on real handwritten word images but covers only its 42 most frequent labels. The H2 CNN and vision-LLM paths are implemented; the CNN checkpoint is gitignored and locally smoke-measured, and the vision-LLM path has no measured metrics, so they remain disabled/default-fallback.

### Adding New Medicines
Edit `backend/app/data/medicines.json` (the authoritative source) with entries following the schema:
```json
{
  "id": "unique-id",
  "name": "Brand Name",
  "generic_name": "Generic Name",
  "strength": "500 mg",
  "form": "tablet",
  "aliases": ["alias1", "alias2"],
  "min_score": 0.0
}
```
`min_score` is optional and raises the per-entry rejection threshold. For bulk edits, use a CSV with columns `id,name,generic_name,strength,form,aliases` (pipe-separated aliases) and `python -m scripts.manage_medicines import data/extra.csv`. Validate first with `python -m scripts.manage_medicines validate`; regenerate SQLite with `python -m scripts.manage_medicines migrate`.

### Testing with Real OCR / Handwriting
Tesseract 5.5.3 is installed on this machine at `C:\Program Files\Tesseract-OCR\tesseract.exe` (English data included). `backend/.env` sets `TESSERACT_CMD` to that path and `app/config.py` loads `.env` automatically at startup, so the default `OCR_BACKEND=auto` selects Tesseract. To force it, set `OCR_BACKEND=tesseract`. For optional deep-learning engines, `pip install easyocr` and/or `pip install paddleocr` (lazy imports; the app runs without them). Then rerun `scripts/benchmark_ocr.py` to compare CER/WER on the synthetic fixtures.

For handwriting, generate and train the synthetic classifier, set `OCR_BACKEND=handwriting`, enable `config/handwriting.yaml` and the `ocr.yaml` engine, then restart. Use `scripts/evaluate_handwriting.py` with your own labelled word images outside the repo; never commit real prescriptions.

For the optional CNN, install `requirements-vision.txt`, run `scripts/train_handwriting_cnn.py` on a manifest, evaluate the `.pt` artifact, then switch `classifier.type` to `torchvision_cnn`. Keep `fallback_to_hog: true` unless you have a measured reason not to.

For the optional vision LLM, set `engines.vision_llm.enabled: true`, provide `VISION_LLM_API_KEY` / `VISION_LLM_MODEL` / `VISION_LLM_API_BASE` in the environment, then use `OCR_BACKEND=vision_llm` for an explicit test. Never use real patient images with a hosted provider without consent and an agreement; compare transcription against a private labelled set before changing defaults.

### Frontend API URL
Set `VITE_API_URL` in frontend `.env` (default `/api` works with Vite proxy or same-origin).

---

## Important Constraints

- **Medical Disclaimer**: All responses include disclaimer; UI shows "Not for clinical use"
- **No PHI in repo**: Never commit real prescriptions or patient data
- **Demo mode**: Default OCR uses synthetic text for development without Tesseract
- **Private persistence**: anonymous scans are memory-only; authenticated scans/history persist in SQLite/PostgreSQL and images stay in private `UPLOAD_DIR`.