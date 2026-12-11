You are working in the MediScan-AI repo (backend in /backend, FastAPI + OpenCV + optional PyTorch). Goal: stop the pipeline from returning medicines that are not in the prescription image, fix CNN training, and expand the medicine database. Work in the numbered stages below. After each stage run `pytest backend/tests -q`, fix any regressions, and commit with a clear message. Do not change anything that is not listed. Do not touch real patient data, and never commit datasets or model weights.

## Known problems (verify each one by reading the code before editing)

1. backend/config/handwriting.yaml: the `classifier:` block is mis-indented. `classifier` parses as null, and `type`, `fallback_to_hog` and `torch` leak to the top level, with duplicate artifact keys. The CNN is therefore never configured and the HOG model is used instead.
2. backend/config/matching.yaml has `min_score: 0.0`, and match_medicine() in app/services/medicines/matcher.py therefore snaps ANY candidate word to the nearest catalogue entry. This is the main cause of invented medicines.
3. HandwritingEngine (app/services/ocr/handwriting.py) emits every crop's prediction prefixed with "medicine: ". The classifier is closed-set (42 RxHand classes, no reject class) and min_score is only 0.30.
4. app/services/handwriting/segmentation.py runs Otsu on the whole CLAHE-enhanced photo, takes the first 12 boxes in (y, x) raster order, and does not remove ruled lines or group by line. Headers and printed text use up the crop budget.
5. DemoEngine returns the fixed demo_prescription.txt for any image when no other engine is available, so the output looks real but ignores the image.
6. scripts/train_handwriting_cnn.py: lr=1e-3 for the whole network after unfreezing (it should be much lower for the backbone), the optimizer is recreated without parameter groups, BatchNorm running stats still update while the backbone is "frozen", Resize((224,224)) distorts the aspect ratio of word crops, and augmentation does not resemble the segmenter's output.
7. Vision LLM (app/services/ocr/vision_llm.py): it receives a denoised, downscaled grayscale image, the prompt emits "[unclear]" tokens that flow into the regex/matcher, and there is no structured output.
8. The catalogue (app/data/medicines.json) has only 12 generic medicines, while the CNN's labels are RxHand brand words.

## Stage 1 – Config and matcher (highest priority)
- Fix handwriting.yaml so `classifier:` contains type, fallback_to_hog, artifact, metadata, min_score and a nested `torch:` block (arch resnet18, artifact data/models/handwriting_cnn.pt, metadata data/models/handwriting_cnn.json, image_size 224, min_score 0.80, batch_size 32, epochs 15, lr 0.001, weight_decay 0.0001, freeze_backbone_epochs 3, device auto, num_workers 0). Remove the duplicate keys. Check config/loader.py validation still passes, and add a test asserting resolve_classifier_settings()["type"] == "torchvision_cnn".
- Set matching.min_score to 0.75 (keep it configurable).
- In match_entities(), when match_medicine() returns None, keep the candidate as an "unverified" item (text, matched_name=None, low confidence) instead of dropping it silently. Update schemas.py (MedicineMatch fields become Optional where needed), the DB model/persistence, and the frontend ResultsPanel so unverified items are clearly labelled "Not recognised – please verify".
- Never let an unverified item receive the catalogue's generic_name, strength or form.
- Add tests: a gibberish candidate returns None/unverified, and a correct misspelling ("paracetmol") still matches.

## Stage 2 – Fallback and abstention
- DemoEngine must only be used when ENV=test or DEMO_MODE=true. Otherwise, return empty text plus the warning "No OCR engine available" and set ocr_engine accordingly.
- HandwritingClassifier: raise the default min_score, and add a margin rule (top1 − top2 ≥ configurable `min_margin`, default 0.25). Support an optional "__background__" label: any prediction of it is discarded.
- Add a `--include-background DIR` option to prepare_rxhand_dataset.py and train_handwriting_cnn.py so non-medicine crops (printed text, numbers, signatures, ruled-line crops) can be added as the "__background__" class. Also add scripts/make_background_crops.py, which runs segment_words() over a folder of prescription images and saves the crops for manual sorting.
- Add temperature scaling: fit a single temperature on the validation logits, store it in the checkpoint, and apply it in TorchHandwritingClassifier.predict_proba.

## Stage 3 – Segmentation
Rewrite segment_words():
1. Deskew, use adaptive (not global) thresholding, and remove long horizontal/vertical lines with morphological opening.
2. Segment into text lines via horizontal projection, then into words within each line, and return crops in true reading order (line, then x).
3. Choose crops by area and ink density, not raster position. Raise max_words to a configurable value (default 30).
4. Add a debug option (env SEGMENT_DEBUG_DIR) that writes every crop and an annotated page image to disk.
Add tests using the fixtures in tests/fixtures/ocr and one synthetic multi-line image.

## Stage 4 – CNN training fixes (scripts/train_handwriting_cnn.py + app/services/ml/handwriting_cnn.py)
- Use parameter groups: head lr = lr, backbone lr = lr × 0.1 (make `backbone_lr_scale` configurable) with a cosine schedule. Do not recreate the optimizer in a way that loses state; add the backbone group at unfreezing instead.
- Keep BatchNorm layers in eval mode while the backbone is frozen.
- Replace Resize((224,224)) with a letterbox transform (scale to fit, pad with white to square). Use the identical function in image_to_tensor() at inference. Store the preprocessing in the checkpoint.
- Augmentation: random crop that includes slivers of neighbouring words, random ruled lines, brightness/contrast jitter, blur, and slight perspective. Add label smoothing 0.05 and early stopping on validation macro-F1 (patience 4).
- Give clear error messages (not just a crash) when a split is missing or labels appear only in validation/test, and print per-split class counts before training.
- In prepare_rxhand_dataset.py, if the CSV carries writer or prescription ids, split by those so the same writer is never in both train and test. Otherwise, print a warning that the split is by image only.
- Add scripts/evaluate_handwriting.py support for evaluating on crops produced by the real segment_words() from a folder of real prescriptions with a labels.json, and report precision and false-positive rate (crops wrongly accepted as medicines) in addition to accuracy.

## Stage 5 – Vision LLM engine
- Send the ORIGINAL colour image (resized only if above the provider limit, long side ≤ 2000 px) rather than the denoised grayscale. Add a `preferred_preprocess: original` option to preprocess.py.
- Change the prompt to require JSON only: {"medicines":[{"text": "<verbatim as written>", "strength": "...|null", "form": "...|null", "frequency": "...|null", "legible": true|false}]}. Parse robustly, strip code fences, drop entries with legible=false, and convert to plain lines for the existing regex stage. Log how many were dropped.
- Make `[unclear]` and similar tokens impossible to reach the matcher.
- Keep it disabled by default. Document OCR_BACKEND=vision_llm, VISION_LLM_API_KEY and the Ollama option in the README, including a PHI warning.

## Stage 6 – Medicine database
Replace app/data/medicines.json (12 entries) with a much larger catalogue and keep the existing schema exactly (read app/services/medicines/models.py and loader.py first, and keep ids stable for the existing 12).
1. Build backend/scripts/build_medicine_catalogue.py that creates the JSON from a curated CSV (backend/data/catalogue_source/medicines.csv) with columns: generic_name, brand_names (semicolon-separated), strength, form, drug_class, source, verified. Validate with the repo's loader and fail on duplicates or missing fields.
2. Seed the CSV with at least 300 commonly prescribed medicines in India/South Asia (analgesics, antibiotics, antacids/PPIs, antihistamines, antidiabetics, antihypertensives, statins, respiratory, vitamins, antiparasitics, GI, thyroid, antifungals, etc.). Include common strengths and forms, and put brand names and common handwriting misspellings in `aliases`.
3. Include a brand-to-generic mapping for every label in the RxHand manifest (data/handwriting/*manifest*.json) so each CNN class resolves to a generic_name. Print any class that cannot be mapped confidently, and leave `verified=false` for those instead of guessing.
4. IMPORTANT: do not invent facts. Mark every row `verified=false` unless it comes from an authoritative source cited in `source` (e.g. CDSCO / NLEM India / Indian Pharmacopoeia / WHO Essential Medicines List). Add a README section telling a pharmacist to review all rows before any real use, and expose `verified` in the API so the UI can show it.
5. Add a per-entry `min_score` (e.g. 0.85) for short or look-alike names (e.g. similar-sounding pairs) so they are not confused. Add a test that fails if two entries are closer than a configurable edit distance without a higher min_score.
6. Add scripts/manage_medicines.py commands (if they do not already exist) to import/export the CSV and to run the validation.

## Stage 7 – Verification
- Add an end-to-end test: for each fixture image, assert that every returned verified medicine appears in the ground-truth labels, and that no medicine is returned for an image with no medicines.
- Run backend/scripts/benchmark_ocr.py and evaluate.py, and write the before/after numbers (false-positive medicines per image, accuracy) into plan/ml-model-status.md without claiming clinical accuracy.
- Finish with a summary of what changed, what could not be verified without real data/weights, and the exact commands to retrain (prepare dataset → train CNN → evaluate on real segmented crops).
---
## Appendix: CNN-RNN-CTC OCR engine (added after Stage 7)

- Optional full-image CNN-RNN-CTC OCR (`backend/app/services/ml/cnn_rnn_ctc.py`, engine in `backend/app/services/ocr/cnn_rnn_ctc.py`): faithful TensorFlow-2/Keras port of `mesolitica/NLP-Models-Tensorflow` `ocr/1.cnn-rnn-ctc.ipynb`. 60x240 gray/255 -> 4x (conv3x3 SAME + BatchNorm + leaky-ReLU(0.01) + maxpool2x2s2, filters 64/128/128/128) -> channels-to-time `[B,128,60]` -> 2xLSTM(256) -> dense `len(charset)+2` -> CTC (blank index 0; beam_search/greedy). Default charset `0123456789+-*()` (original Baidu arithmetic set); use a custom charset incl. letters for prescription text.
- Off by default; always registered so an explicit selection reports `cnn_rnn_ctc-unavailable`. Requires optional TensorFlow (`backend/requirements-ocr-tf.txt`), a locally trained artifact (`python scripts/train_cnn_rnn_ctc.py --data-dir <labelled> --labels-format pairs --charset-from-data` -> `data/models/cnn_rnn_ctc/`, gitignored), `engines.cnn_rnn_ctc.enabled: true` in `backend/config/ocr.yaml`, and `OCR_BACKEND=cnn_rnn_ctc`. Local-only (nothing leaves the machine); no trained weights shipped; no clinical accuracy claim; keep user verification. Status is exposed as `trained_models.cnn_rnn_ctc` in `/api/model-info`. Dataset for training: images + `labels.txt` (`baidu` one-label-per-line with `0.png,1.png,...`, or `pairs` image<TAB>label). Never commit real prescriptions.
- Safety tests (no TensorFlow required): `backend/tests/test_cnn_rnn_ctc.py`.
