# Transfer-learning CNN + vision LLM (Phase H2)

This document covers the two optional deep models added on top of the
handwriting-first Phase H1 pipeline:

1. **Transfer-learning word-crop classifier** — a torchvision CNN used as an
   alternative to HOG + logistic regression.
2. **Vision-LLM OCR engine** — full-image transcription for handwritten
   prescriptions, plugged into the existing OCR registry.

Both are **off by default** except for the existing HOG handwriting path. No
CNN or vision-LLM metric in this repository is a clinical claim. The default
install must remain lightweight and must continue to work without torch or an
external API key.

## 1. Transfer-learning word classifier

### Role

The CNN replaces only the classifier inside the existing handwriting path:

```text
prescription image
  -> preprocess(mode="handwriting")
  -> segment_words()
  -> HandwritingMedicineClassifier
       -> hog_logreg (.joblib)          # default
       -> torchvision_cnn (.pt)         # optional
  -> "medicine: <predicted word>"
  -> regex / fuzzy matcher / confidence / user verification
```

It is still a **closed-vocabulary word classifier**. It does not read whole
prescriptions, strengths, frequencies or durations from pixels.

### Artifact location

| File | Purpose |
| --- | --- |
| `backend/data/models/handwriting_cnn.pt` | Checkpoint: `state_dict`, architecture, labels, image size, normalisation, seed, note |
| `backend/data/models/handwriting_cnn.json` | Metrics card: split counts, train/validation/test metrics, configuration, history |

`backend/data/models/` is gitignored, so neither weights nor metrics cards are
committed. Retrain locally after cloning.

### Files

| File | Role |
| --- | --- |
| `backend/requirements-vision.txt` | Optional `torch` + `torchvision` install |
| `backend/config/handwriting.yaml` | `classifier.type`, artefacts, training hyperparameters, HOG fallback |
| `backend/config/loader.py` | Validates classifier type and torch block |
| `backend/app/services/ml/handwriting_cnn.py` | Lazy torch import, model builder, freeze helpers, preprocessing, checkpoint inference |
| `backend/app/services/ml/handwriting_classifier.py` | Lazy `HandwritingClassifier` adapter, `.joblib`/`.pt` dispatch, label mapping, thresholding, safe HOG fallback |
| `backend/scripts/train_handwriting_cnn.py` | Fine-tuning, validation checkpoint selection, metrics card |
| `backend/scripts/evaluate_handwriting.py` | Evaluates either `.joblib` or `.pt` with the runtime abstention threshold |
| `backend/tests/test_vision_models.py` | Configuration and missing-dependency safety tests |
| `backend/tests/test_handwriting_cnn_integration.py` | Lazy loading, checkpoint labels, image size, threshold, invalid input and fallback tests |

### Data format

The existing manifest is reused unchanged:

```json
{"samples": [
  {"image": "P0001.jpg", "label": "napa", "split": "train"},
  {"image": "P0002.jpg", "label": "omeprazole", "split": "validation"},
  {"image": "P0003.jpg", "label": "paracetamol", "split": "test"}
]}
```

Paths are relative to the manifest directory. Labels in validation/test must
also exist in train; the training script refuses silent label leakage.

For RxHand:

```powershell
cd backend
py scripts/prepare_rxhand_dataset.py `
  --csv "../RxHand Original/Prescription_Labels.csv" `
  --images "../RxHand Original/RxHand-Handwritten Prescription Word Image Dataset" `
  --output "data/handwriting/rxhand_manifest_min20.json" `
  --min-count 20 --seed 42
```

### Training

```powershell
cd backend
py -m pip install -r requirements-vision.txt

py scripts/train_handwriting_cnn.py `
  --data data/handwriting/rxhand_manifest_min20.json `
  --arch resnet18 `
  --image-size 224 `
  --epochs 15 `
  --freeze-backbone-epochs 3 `
  --device auto `
  --seed 42 `
  --note "RxHand word crops only; not a clinical claim."
```

Default output:

- `data/models/handwriting_cnn.pt`
- `data/models/handwriting_cnn.json`

Notes:

- ImageNet weights are loaded by default (`--no-pretrained` disables this).
- Pretrained torchvision builders require `num_classes == 1000` when weights are
  supplied. `create_model()` therefore builds the pretrained backbone without a
  `num_classes` override and swaps in a fresh linear head for the target classes.
  This keeps ImageNet features and supports every architecture in
  `SUPPORTED_ARCHITECTURES`.
- The classifier head is trained first while the backbone is frozen, then the
  whole network is fine-tuned.
- Class weights compensate for imbalanced labels.
- Augmentation runs on train only. Validation/test use resize + normalisation.
- The checkpoint with the best validation macro-F1 is kept; test is evaluated
  once at the end.
- On Windows keep `--num-workers 0` unless you have verified worker behaviour.
- Use `--device cpu` if CUDA is unavailable or unstable.

### Evaluation

```powershell
py scripts/evaluate_handwriting.py `
  --data data/handwriting/rxhand_manifest_min20.json `
  --artifact data/models/handwriting_cnn.pt `
  --split test --min-score 0.30 `
  --note "RxHand real handwriting held-out test; word recognition only, not clinical accuracy."
```

A local 15-epoch CPU run completed on the RxHand 42-label split and the
checkpoint reloaded successfully. At the default `--min-score 0.30` the held-out
test split (292 word crops) scored 0.9315 accuracy with 0.9416 precision, 0.9384
recall and 0.9400 F1, with one abstention. The checkpoint and metrics card are
gitignored and not committed; this is one local word-recognition run, not a
clinical or comparative claim.

### Activation

After held-out metrics exist and are acceptable:

```yaml
# backend/config/handwriting.yaml
handwriting:
  enabled: true
  classifier:
    type: torchvision_cnn
```

Keep `fallback_to_hog: true` so a missing/broken torch checkpoint falls back to
the existing joblib artefact. Restart the API and check `/api/model-info`:

- `trained_models.handwriting_medicine.classifier_type` should be
  `torchvision_cnn`;
- `architecture` should be the chosen torchvision model;
- `available` should be true only when the checkpoint loaded.

If torch is absent or the checkpoint is invalid, the path logs a warning and
uses the HOG artefact. Missing dependencies never abort a scan.

### Limitations

- Closed vocabulary; unknown medicines cannot be predicted.
- Random word-crop splits can overestimate generalisation; writer/prescription
  level splits are required for a stronger estimate.
- No strength/frequency/duration extraction from handwriting pixels.
- CPU training is slow; GPU memory and PyTorch platform support vary.
- No clinical validation exists.

## 2. Vision-LLM OCR engine

### Role

The vision LLM is an **OCR engine**, not a replacement for matching,
confidence or verification:

```text
prescription image
  -> preprocess(mode="enhanced")
  -> vision_llm provider (hosted or local)
  -> plain transcription text
  -> existing regex/extraction
  -> fuzzy medicine matching
  -> confidence + user verification
```

It is best suited to full handwritten prescriptions where word segmentation is
not reliable. It can also be compared with Tesseract on typed fixtures.

### Provider choices

| Provider | Transport | Privacy | Requirements |
| --- | --- | --- | --- |
| `openai_compatible` | `POST {api_base}/chat/completions` with a PNG data URL | Image leaves the machine | `VISION_LLM_API_KEY`, model name, base URL |
| `ollama` | `POST {api_base}/api/generate` with base64 images | Image stays on the configured local server | Ollama running with a vision model |

OpenAI-compatible covers OpenAI, OpenRouter, vLLM, LM Studio and similar
services. There is no local `transformers` loader yet; that would add a large
runtime dependency and model-specific code.

### Files

| File | Role |
| --- | --- |
| `backend/app/services/ocr/vision_llm.py` | Engine, providers, image encoding, secret-free status |
| `backend/app/services/ocr/__init__.py` | Registers `vision_llm` so explicit selection fails safe |
| `backend/config/ocr.yaml` | Provider, model, prompt, timeout, priority |
| `backend/config/confidence.yaml` | OCR reliability score for `vision_llm` |
| `backend/.env.example` | Key/model/base placeholders |
| `backend/tests/test_vision_models.py` | Disabled/key-missing/mock-transcription tests |

### Configuration

```yaml
# backend/config/ocr.yaml
engines:
  vision_llm:
    enabled: false
    priority: 4
    preferred_preprocess: enhanced
    provider: openai_compatible   # or ollama
    model: gpt-4.1-mini
    api_base: https://api.openai.com/v1
    api_key_env: VISION_LLM_API_KEY
    timeout_seconds: 60
    max_tokens: 1024
    temperature: 0
    prompt: |
      Transcribe this handwritten prescription image exactly...
```

Never put an API key in YAML. Set it in `backend/.env` or the shell:

```powershell
$env:VISION_LLM_PROVIDER = "openai_compatible"   # optional override
$env:VISION_LLM_API_KEY = "..."
$env:VISION_LLM_MODEL = "gpt-4.1-mini"
$env:VISION_LLM_API_BASE = "https://api.openai.com/v1"
```

For local Ollama:

```yaml
provider: ollama
model: qwen2.5-vl
api_base: http://localhost:11434
```

### Enabling

1. Set `enabled: true` in `config/ocr.yaml`.
2. Choose a provider/model and provide credentials.
3. Select it explicitly for a scan:

```powershell
$env:OCR_BACKEND = "vision_llm"
uvicorn app.main:app --reload --port 8000
```

Or leave `OCR_BACKEND=auto` and adjust the engine `priority`. Explicit selection
is safer because a failed VLM returns `vision_llm-unavailable` / `vision_llm-error`
instead of silently switching to demo.

### Evaluation

For labelled full prescription images, keep data outside the repository and run
the existing engine-agnostic benchmark:

```powershell
py scripts/benchmark_ocr.py `
  --data "C:\Users\User\MyMedData\labelled_prescriptions.json" `
  --engines tesseract,vision_llm --no-save
```

The fixture format is the same as `tests/fixtures/ocr/labels.json`:

```json
{"samples": [{"image": "rx001.png", "text": "Paracetamol 500 mg tablet twice daily"}]}
```

CER/WER measure transcription only. Medicine extraction, matching and user
verification still need end-to-end labelled evaluation.

### Privacy and safety

- **PHI**: hosted providers receive the image. Do not enable with real patient
  data without consent, a data-processing agreement and an approved retention
  policy.
- **Hallucination**: vision LLMs can invent drug names, strengths or
  frequencies. Fuzzy matching and mandatory user verification remain in force.
- **Logs**: the engine does not log images, API keys or transcription text.
  Error messages use exception type names only.
- **Determinism**: temperature is 0, but hosted models can change. Record the
  provider, model ID and evaluation date in any report.
- **Cost/latency**: API calls are slow and paid. Timeouts are configured; a
  failed call never aborts the scan.

## 3. Enablement gate

The current committed defaults are deliberately conservative:

- `classifier.type: hog_logreg` — existing HOG model remains active.
- `vision_llm.enabled: false` — no image leaves the machine.
- `fallback_to_hog: true` — missing torch artifacts degrade safely.
- `backend/data/models/` is gitignored; no weights are committed.

Do not switch defaults until:

1. a held-out split exists and is documented;
2. the CNN is compared with the HOG baseline on the same split;
3. the VLM is compared with Tesseract/handwriting on the same labelled set;
4. limitations and provenance are recorded in `MODEL.md`;
5. the operator accepts the privacy implications of the chosen VLM provider.

No accuracy claim may be made from synthetic fixtures, word-level labels or a
closed vocabulary.
