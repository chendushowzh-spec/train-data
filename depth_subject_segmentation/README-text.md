# Text-guided subject segmentation — SAM 3 + ModelScope

This is the text-guided branch of the depth-guided subject segmentation project. It uses the **official Meta SAM 3 implementation** for inference and downloads the `sam3.pt` checkpoint from the public ModelScope model repository `facebook/sam3`. Hugging Face is not used for checkpoint downloading.

Input: original LQ RGB image + one or more short text concepts. Optional aligned depth map is used only to rank SAM 3's existing candidate masks. Output: original-resolution binary mask for the existing Flux2 Klein LQ + mask restoration pipeline.

## 1. Environment

SAM 3 is a large model. Follow the current [official SAM 3 installation instructions](https://github.com/facebookresearch/sam3) for the compatible Python, PyTorch, torchvision and CUDA versions. The upstream README currently recommends Python 3.12+, PyTorch 2.7+ and CUDA 12.6+ for its GPU setup. A dedicated Linux/Conda environment is recommended; Windows compatibility is not guaranteed by this experimental project. CPU inference may work but will be slow.

Install a matching PyTorch + torchvision build first. Then, from this directory:

```bash
pip install -r requirements-text.txt
```

The requirements install the official SAM 3 source package and ModelScope SDK. The official package includes the BPE vocabulary used by the text encoder.

## 2. Download weights from ModelScope

The default model repository is [facebook/sam3 on ModelScope](https://www.modelscope.cn/models/facebook/sam3). Only `sam3.pt` is downloaded; the large checkpoint is cached locally and is not committed to GitHub.

Download explicitly:

```bash
python download_sam3.py
```

Choose a cache directory:

```bash
python download_sam3.py --cache-dir ./weights/modelscope
```

The inference script also downloads the checkpoint automatically on first run. To use an already downloaded checkpoint and skip ModelScope:

```bash
python text_segment.py --image lq.png --text "bracelet" --checkpoint ./weights/sam3.pt
```

No Hugging Face login is required by this code path. If ModelScope access/network is unavailable, download the checkpoint through the ModelScope page and pass its local path with `--checkpoint`.

## 3. Inference

Basic text-guided segmentation:

```bash
python text_segment.py --image lq.png --text "bracelet" --out outputs/bracelet
```

Text + depth-based candidate ranking:

```bash
python text_segment.py --image lq.png --text "bracelet" --depth depth.npy --depth-weight 0.25 --out outputs/bracelet_depth
```

Alternative concept phrases (each prompt produces its own candidate set):

```bash
python text_segment.py --image lq.png --text "bracelet" --text "bangle" --depth depth.npy --out outputs/bracelet_multi
```

Use a different empty output directory for each run. Recommended prompts are short English noun phrases (for example `"bracelet"`, `"metal bracelet"`, `"butterfly"`). A longer prompt containing words such as "entire" does not guarantee complete segmentation.

Useful options:

- `--threshold 0.5`: SAM 3 confidence threshold.
- `--min-area 0.0005 --max-area 0.95`: reject tiny or near-full-image masks.
- `--select best`: select the highest-ranked candidate.
- `--index 2`: select candidate number 2 after ranking (zero-based).
- `--select union`: union all detections for one prompt; this may combine multiple instances and is not necessarily one photographic subject.
- `--device auto|cpu|cuda|cuda:0`: inference device.
- `--modelscope-id facebook/sam3`: alternative ModelScope repository ID.
- `--cache-dir ./weights/modelscope`: ModelScope cache location.

## 4. Outputs

```text
outputs/bracelet/
├── mask.png                 # selected single-channel 0/255 mask
├── overlay.png              # selected mask overlay
├── candidate_000.png        # ranked candidate masks
├── overlay_000.png
└── results.json             # scores, boxes, prompt, area and config
```

The output mask is aligned to the original LQ image size. Preserve your existing Flux2 Klein mask preprocessing and normalization.

## 5. Depth reranking limitation

The optional depth score measures multi-scale depth-edge support along the candidate boundary:

`rank_score = (1 - depth_weight) * SAM_confidence + depth_weight * depth_edge_score`

It **only ranks masks already produced by SAM 3**. It cannot recover a missing section of a bracelet or repair a boundary. It may also favor internal depth discontinuities. Treat it as an experimental heuristic, tune it on validation data, and compare against text-only results. Holes are not automatically filled, which is useful for ring/bracelet-like objects.

## 6. Python API

```python
from PIL import Image
from text_segment import TextSegmenter, rank_candidates, select_mask

segmenter = TextSegmenter(device="cuda")  # downloads sam3.pt from ModelScope on first run
image = Image.open("lq.png").convert("RGB")
candidates = segmenter.predict(image, ["bracelet", "bangle"], threshold=0.5)
ranked = rank_candidates(candidates)
mask = select_mask(ranked)  # H x W bool, or None if no valid detection
```

For offline/local checkpoint inference:

```python
segmenter = TextSegmenter(checkpoint="./weights/sam3.pt", device="cuda")
```

## 7. Tests and reproducibility

The ranking and checkpoint-path tests do not download weights or initialize SAM 3:

```bash
python -m unittest discover -s tests -p "test_text_segment.py"
```

Record the ModelScope model ID, revision, checkpoint file hash, SAM 3 source commit, prompt text, confidence threshold and depth weight for research experiments. Do not commit model weights, access tokens or private images.

This code has been updated to the official Meta SAM 3 image API and ModelScope checkpoint format. End-to-end model inference still needs to be run in the target environment with the downloaded checkpoint.
