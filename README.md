# Alt-Text Image Captioning with BLIP-2 + LoRA on VizWiz

Fine-tuning **BLIP-2 (OPT-2.7B)** with LoRA adapters on **VizWiz-Captions** to write accurate assistive alt-text for photos taken by blind and low-vision users, read visible text via **RapidOCR**, and refuse honestly when images are too degraded to describe.

## Key Engineering Highlights
- **Backbone & T4 Hardware Fit:** Chose `Salesforce/blip2-opt-2.7b` (`fp16`) over Flan-T5-XL (avoids fp16 overflow on T4s without BF16). Pre-cached frozen ViT-g + Q-Former `32 x 2560` embeddings once (~3.7 GB) and trained OPT LoRA via `torchrun` DDP across `T4 x2` (`0.000000` loss equivalence verified).
- **OCR Engine Selection:** Benchmarked `EasyOCR` vs `RapidOCR (PP-OCRv6)` on real tilted/blurred text; `RapidOCR` significantly outperformed `EasyOCR` on accuracy and CPU startup (`0.02s`), and `max_side=1024` doubled throughput while improving detection hits (`27/30`). Added `clean_ocr_tokens_v3` to strip 1-char noise and barcode hashes while keeping brands (`LG`, `Ensure`) and units (`17g`, `650g`).
- **Unclear-Image Calibration:** Calibrated synthetic degradations (`gaussian`, `motion`, `dark`, `occlude`) on `dev` using CLIP similarity drop (`< 10th percentile` of clean dev & drop >= `0.08`), combined with VizWiz `is_precanned >= 3` labels (~11.3% unclear training mix).
- **Decoding Bug Fix (`transformers 5.20.2`):** Found that BLIP-2's default `generation_config` sets `eos_token_id=50118` (`\n`) rather than OPT's `2` (`</s>`), and `Blip2.generate()` concatenates image embeddings onto `Blip2Processor`'s `<image>` placeholders. Fixed both via explicit `eos_token_id=2` and direct `language_model.generate(inputs_embeds=...)`.

## Results on Held-Out `val` Split (7,750 images; 7,542 with valid captions)

| Model | Avg Words | BLEU-4 | METEOR | ROUGE-L | CIDEr | CLIPScore | RefCLIPScore | Unsup. Noun % *(excl. OCR)* | OCR Adoption | Unclear Recall (n=751) | False Unclear (n=5,222) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Zero-Shot (`empty`)** | 9.87 | 24.73 | 20.91 | 46.82 | 77.06 | 0.7500 | 0.7846 | 38.00% | 34.01% | 0.00% | **0.00%** |
| **Track A (`q,v`, Native Refs)** | 10.79 | **29.97** | **24.50** | **51.60** | **97.66** | 0.7616 | **0.7988** | 31.34% | 51.10% | 27.43% | **0.00%** |
| **Phase 4 (`q,v`, Unclear-Aware)** | 11.02 | 26.77 | 22.01 | 46.87 | 88.89 | 0.7417 | 0.7846 | **28.85%** | 50.29% | 72.17% | 3.24% |
| **Track B v2 (`q,v`, Forced 20–40w)** | **19.37** | 15.20 | 21.70 | 37.23 | 30.85 | **0.7617** | 0.7713 | 42.98% | **89.42%** | **76.56%** | 3.10% |
| **V3 Flagship (`q,k,v,o` + OCRv3)** | 13.03 | 20.16 | 20.78 | 40.45 | 72.45 | 0.7528 | 0.7787 | 37.96% **(`24.74%`)** | 72.82% | 75.10% | 4.17% |

### Synthetic Gaussian Blur Severity Curve (% Flagged Unclear, 50 `dev` images)

| Model | L0 (Clean) | L1 (Mild) | L2 (Medium) | L3 (Heavy) | L4 (Severe) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Track A | 0.0% | 0.0% | 0.0% | 0.0% | 12.0% |
| Phase 4 | 0.0% | 12.0% | 64.0% | 92.0% | **100.0%** |
| V3 Flagship | 0.0% | 16.0% | 72.0% | **94.0%** | 98.0% |

## Honest Limitations & Trade-offs
1. **Length vs Hallucination Trade-off:** Forcing 20–40 word targets (Track B v2) pushed `CLIPScore` to `0.7617` and OCR adoption to `89.4%`, but caused repetition padding on simple scenes and over-copying of noisy OCR (`42.98%` unsup. nouns). V3 Flagship resolves this with concise grounded fusion (`13.03` avg words, `24.74%` OCR-aware unsup. nouns, `72.8%` OCR adoption).
2. **Evaluation Proxies:** VizWiz-Captions has no bounding-box object labels, so unsupported-object rate uses `spaCy` noun lemmas + WordNet synonyms against the 5 references (which penalizes valid OCR words unless OCR is included). SPICE was omitted due to OpenJDK 21 module reflection errors in `spice-1.0.jar`.
