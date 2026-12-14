"""Text-conditioned subject segmentation with official SAM 3 and ModelScope weights."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from sam3_modelscope import DEFAULT_MODELSCOPE_ID, download_sam3_checkpoint


def depth_edges(path, shape):
    """Aligned relative depth; no assumption about near/far polarity."""
    path = Path(path)
    if path.suffix.lower() == ".npy":
        depth = np.load(path, allow_pickle=False)
    else:
        depth = np.asarray(Image.open(path).convert("F"))
    depth = np.asarray(depth, dtype=np.float32)
    if depth.ndim != 2 or depth.shape != shape or not np.isfinite(depth).all():
        raise ValueError("Depth must be a finite H x W map aligned with the input image")
    lo, hi = np.percentile(depth, [1, 99])
    if hi <= lo:
        lo, hi = float(depth.min()), float(depth.max())
    if hi <= lo:
        return None
    d = np.clip((depth - lo) / (hi - lo), 0, 1)
    edge = np.maximum.reduce(
        [s * ndi.gaussian_gradient_magnitude(d, s) for s in (1.0, 2.0, 4.0)]
    )
    positive = edge[edge > 1e-7]
    if not positive.size:
        return None
    edge = np.clip(edge / max(float(np.quantile(positive, 0.95)), 1e-7), 0, 1)
    return ndi.maximum_filter(edge, size=5)


def rank_candidates(candidates, edges=None, depth_weight=0.25,
                    min_area=0.0005, max_area=0.95):
    """Rank existing instance masks; never grow masks or fill their holes."""
    if not 0 <= depth_weight <= 1 or not 0 <= min_area < max_area <= 1:
        raise ValueError("Invalid ranking weights or area limits")
    ranked = []
    for candidate in candidates:
        mask = np.asarray(candidate["mask"], dtype=bool)
        confidence = float(candidate["confidence"])
        if mask.ndim != 2 or not np.isfinite(confidence):
            raise ValueError("Invalid candidate")
        area = float(mask.mean())
        if not mask.any() or not min_area <= area <= max_area:
            continue
        edge_score = None
        if edges is not None:
            if edges.shape != mask.shape:
                raise ValueError("Depth and mask shapes differ")
            contour = mask & ~ndi.binary_erosion(mask, border_value=1)
            if contour.any():
                edge_score = float(edges[contour].mean())
        score = (
            confidence if edge_score is None
            else (1 - depth_weight) * confidence + depth_weight * edge_score
        )
        ranked.append({
            **candidate,
            "mask": mask,
            "area": area,
            "depth_edge_score": edge_score,
            "rank_score": score,
        })
    return sorted(ranked, key=lambda item: item["rank_score"], reverse=True)


def select_mask(ranked, mode="best", index=None):
    if not ranked:
        return None
    if index is not None:
        if index < 0 or index >= len(ranked):
            raise ValueError("Candidate index out of range")
        return ranked[index]["mask"].copy()
    if mode == "best":
        return ranked[0]["mask"].copy()
    if mode == "union":
        return np.logical_or.reduce([item["mask"] for item in ranked])
    raise ValueError("Unknown selection mode")


class TextSegmenter:
    """Official Meta SAM 3 image predictor; weights are fetched from ModelScope."""

    def __init__(
        self,
        checkpoint=None,
        modelscope_id=DEFAULT_MODELSCOPE_ID,
        cache_dir=None,
        revision=None,
        device="auto",
        confidence_threshold=0.5,
    ):
        import torch
        try:
            from sam3.model_builder import build_sam3_image_model
            from sam3.model.sam3_image_processor import Sam3Processor
        except ImportError as exc:
            raise RuntimeError(
                "The official SAM 3 package is not installed. See README-text.md "
                "for the supported PyTorch/CUDA setup and installation command."
            ) from exc

        self.torch = torch
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {device}")
        self.device = device

        if checkpoint:
            checkpoint_path = Path(checkpoint).expanduser().resolve()
            if not checkpoint_path.is_file():
                raise FileNotFoundError(f"SAM 3 checkpoint not found: {checkpoint_path}")
        else:
            checkpoint_path = download_sam3_checkpoint(
                model_id=modelscope_id,
                cache_dir=cache_dir,
                revision=revision,
            )

        # Build on CPU first so device strings such as cuda:1 are handled correctly.
        # load_from_HF=False guarantees that the official builder never tries HF.
        self.model = build_sam3_image_model(
            checkpoint_path=str(checkpoint_path),
            load_from_HF=False,
            device="cpu",
            eval_mode=True,
            enable_segmentation=True,
            enable_inst_interactivity=False,
            compile=False,
        )
        self.model = self.model.to(self.device).eval()
        self.processor = Sam3Processor(
            self.model,
            device=self.device,
            confidence_threshold=confidence_threshold,
        )
        self.checkpoint_path = str(checkpoint_path)

    def predict(self, image, prompts, threshold=0.5):
        """Return all SAM 3 instances matching each short text concept."""
        if isinstance(prompts, str):
            prompts = [prompts]
        if not prompts or any(not isinstance(p, str) or not p.strip() for p in prompts):
            raise ValueError("At least one nonempty text concept is required")
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between 0 and 1")

        image = image.convert("RGB")
        state = self.processor.set_image(image)
        candidates = []

        for prompt in prompts:
            self.processor.confidence_threshold = threshold
            output = self.processor.set_text_prompt(prompt=prompt, state=state)

            masks = output["masks"]
            scores = output["scores"]
            boxes = output["boxes"]

            if masks.ndim == 4 and masks.shape[1] == 1:
                masks = masks[:, 0]
            if masks.ndim != 3:
                raise RuntimeError(f"Unexpected SAM 3 mask tensor shape: {tuple(masks.shape)}")

            masks_np = masks.detach().cpu().numpy().astype(bool)
            scores_np = scores.detach().cpu().numpy().reshape(-1)
            boxes_np = boxes.detach().cpu().numpy()

            for mask, score, box in zip(masks_np, scores_np, boxes_np):
                if mask.shape != (image.height, image.width):
                    raise RuntimeError(
                        f"Unexpected SAM 3 mask size {mask.shape}; "
                        f"expected {(image.height, image.width)}"
                    )
                candidates.append({
                    "mask": mask,
                    "confidence": float(score),
                    "box": box.astype(float).tolist(),
                    "prompt": prompt,
                })
        return candidates


def save_mask(path, mask):
    Image.fromarray(np.asarray(mask, dtype=np.uint8) * 255).save(path)


def save_overlay(path, image, mask):
    arr = np.asarray(image.convert("RGB")).copy()
    arr[mask] = (0.60 * arr[mask] + 0.40 * np.array([0, 255, 80])).astype(np.uint8)
    border = mask & ~ndi.binary_erosion(mask, border_value=1)
    arr[border] = [255, 50, 50]
    Image.fromarray(arr).save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help="Original LQ RGB image")
    parser.add_argument(
        "--text", action="append", required=True,
        help="Short concept phrase; repeat to generate alternative candidates",
    )
    parser.add_argument("--depth", help="Optional aligned depth image or .npy")
    parser.add_argument("--depth-weight", type=float, default=0.25)
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="SAM 3 confidence threshold")
    parser.add_argument("--min-area", type=float, default=0.0005)
    parser.add_argument("--max-area", type=float, default=0.95)
    parser.add_argument("--select", choices=["best", "union"], default="best")
    parser.add_argument("--index", type=int, help="Choose ranked candidate (0-based)")
    parser.add_argument("--checkpoint", help="Local sam3.pt; skips ModelScope download")
    parser.add_argument("--modelscope-id", default=DEFAULT_MODELSCOPE_ID)
    parser.add_argument("--cache-dir", help="Optional ModelScope cache directory")
    parser.add_argument("--revision", help="Optional ModelScope revision")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--out", default="text_outputs")
    args = parser.parse_args()

    if args.select == "union" and len(args.text) != 1:
        parser.error("Union requires one concept prompt; use repeated prompts with --select best")
    if args.index is not None and args.select != "best":
        parser.error("--index can only be used with --select best")

    image = Image.open(args.image).convert("RGB")
    edges = depth_edges(args.depth, (image.height, image.width)) if args.depth else None
    dest = Path(args.out)
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        parser.error("Output directory must be empty; use a new --out for each run")

    segmenter = TextSegmenter(
        checkpoint=args.checkpoint,
        modelscope_id=args.modelscope_id,
        cache_dir=args.cache_dir,
        revision=args.revision,
        device=args.device,
        confidence_threshold=args.threshold,
    )
    candidates = segmenter.predict(image, args.text, threshold=args.threshold)
    ranked = rank_candidates(
        candidates, edges, args.depth_weight, args.min_area, args.max_area
    )
    mask = select_mask(ranked, args.select, args.index)

    dest.mkdir(parents=True, exist_ok=True)
    details = []
    for i, item in enumerate(ranked):
        filename = f"candidate_{i:03d}.png"
        save_mask(dest / filename, item["mask"])
        save_overlay(dest / f"overlay_{i:03d}.png", image, item["mask"])
        details.append({
            key: value for key, value in item.items() if key != "mask"
        } | {"index": i, "file": filename})

    metadata = {
        "status": "ok" if mask is not None else "no_match",
        "checkpoint": segmenter.checkpoint_path,
        "raw_count": len(candidates),
        "candidate_count": len(ranked),
        "depth_used": edges is not None,
        "config": vars(args),
        "candidates": details,
    }
    (dest / "results.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if mask is None:
        print("No valid mask. Check results.json or adjust prompts/thresholds.")
        return 2

    save_mask(dest / "mask.png", mask)
    save_overlay(dest / "overlay.png", image, mask)
    print(f"Saved {len(ranked)} candidates and selected mask to {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
