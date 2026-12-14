# Text-guided subject segmentation — SAM 3

Independent experimental baseline for the existing Flux2 Klein LQ + binary mask restoration model. Input: RGB LQ + short text concept; output: aligned binary mask. Optional depth-based candidate reranking. No training or VLM required.

## Install

Use a separate Python 3.10+ environment and install PyTorch appropriate for your GPU/CUDA version (CPU is also supported, but may be slow). Then run:

```bash
pip install -r requirements-text.txt
hf auth login
```

Request/accept access at https://huggingface.co/facebook/sam3 before the first model download. Do not store tokens in source code. Inference uses local weights, not a hosted inference API. Use --model /path/to/local/sam3 for an existing model directory.

## CLI

```bash
python text_segment.py --image lq.png --text "bracelet" --out outputs/text
python text_segment.py --image lq.png --text "bracelet" --text "bangle" --depth depth.npy --out outputs/text_depth
python text_segment.py --image lq.png --text "butterfly" --threshold 0.35 --mask-threshold 0.4 --out outputs/butterfly
python text_segment.py --image lq.png --text "flower" --select union --out outputs/flowers
```

Run from depth_subject_segmentation/. Use a different/empty output directory for each run. Short English noun phrases are recommended. Repeated --text prompts generate alternative candidates; best mode selects a single candidate. Union mode intentionally restores all matching instances for one concept, not necessarily one photographic subject. Use --index N to select a ranked candidate manually. Do not assume a longer prompt containing "entire" guarantees completeness.

Output: mask.png (single-channel 0/255 PNG, original LQ resolution), overlay.png, candidate_NNN.png, overlay_NNN.png and results.json with confidence, bounding box, prompt, rank score and area. If no valid instance survives filtering, results.json is written, exit code is 2, and no final mask is produced.

The optional depth map must be aligned and have the same spatial size. Raw float .npy is preferred. Depth ranking mixes SAM confidence and mean multiscale depth-edge support along mask boundaries. --depth-weight 0 disables its effect. It only ranks existing masks; it does not add missed object regions or claim to refine pixel boundaries. Holes are not filled automatically (important for bracelets). Depth ranking may favor internal depth discontinuities; it is a heuristic, not a validated completeness metric.

## Python API

```python
from PIL import Image
from text_segment import TextSegmenter, rank_candidates, select_mask
model = TextSegmenter(device="cuda")
image = Image.open("lq.png").convert("RGB")
candidates = model.predict(image, ["bracelet", "bangle"])
mask = select_mask(rank_candidates(candidates))
# mask is H x W bool, or None when no candidate is valid.
# Keep your existing Flux2 Klein mask preprocessing and normalization.
```

## Research comparison

Use the same restoration checkpoint and held-out scenes. Compare text-only (one prompt, no depth), prompt ensemble (alternative phrases), and text + depth reranking. Compare against existing LDF and depth-only methods. Report strong-defocus subject recall, background false-positive rate and restoration quality. Select thresholds on validation, not test. The depth heuristic does not resolve two identical objects with the same text; use candidate selection or a more specific concept.

API reference: https://huggingface.co/docs/transformers/v5.6.2/model_doc/sam3

Lightweight tests (no model download): python -m unittest discover -s tests -p test_text_segment.py

This is an experimental implementation; end-to-end SAM 3 inference and real-image robustness need validation. No weights, tokens or private image data are committed.
