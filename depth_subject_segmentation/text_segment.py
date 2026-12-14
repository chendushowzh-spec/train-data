"""Text-conditioned subject segmentation (SAM 3), with optional depth reranking."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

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
    d = np.clip((depth-lo)/(hi-lo), 0, 1)
    edge = np.maximum.reduce([s*ndi.gaussian_gradient_magnitude(d, s) for s in (1., 2., 4.)])
    # Relative edge strength; use a nonzero percentile to handle sparse edges.
    positive = edge[edge > 1e-7]
    if not positive.size:
        return None
    edge = np.clip(edge/max(float(np.quantile(positive, .95)), 1e-7), 0, 1)
    return ndi.maximum_filter(edge, size=5)

def rank_candidates(candidates, edges=None, depth_weight=.25, min_area=.0005, max_area=.95):
    """Rank existing instance masks; never grow masks or fill their holes."""
    if not 0 <= depth_weight <= 1 or not 0 <= min_area < max_area <= 1:
        raise ValueError("Invalid ranking weights or area limits")
    ranked = []
    for candidate in candidates:
        mask = np.asarray(candidate["mask"], dtype=bool)
        if mask.ndim != 2 or not np.isfinite(candidate["confidence"]):
            raise ValueError("Invalid candidate")
        area = float(mask.mean())
        if not mask.any() or not min_area <= area <= max_area:
            continue
        edge_score = None
        if edges is not None:
            if edges.shape != mask.shape:
                raise ValueError("Depth and mask shapes differ")
            # Evaluate both exterior and interior boundaries, including holes.
            contour = mask & ~ndi.binary_erosion(mask, border_value=1)
            if contour.any():
                edge_score = float(edges[contour].mean())
        conf = float(candidate["confidence"])
        score = conf if edge_score is None else (1-depth_weight)*conf + depth_weight*edge_score
        ranked.append(dict(candidate, mask=mask, area=area, depth_edge_score=edge_score, rank_score=score))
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
    """Load once, reuse for multiple images or concepts. No external inference API."""
    def __init__(self, model_id="facebook/sam3", device="auto"):
        import torch
        from transformers import Sam3Model, Sam3Processor
        self.torch = torch
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.processor = Sam3Processor.from_pretrained(model_id)
        self.model = Sam3Model.from_pretrained(model_id).to(self.device).eval()

    def predict(self, image, prompts, threshold=.5, mask_threshold=.5):
        """Return all matching instances for each short concept phrase."""
        if isinstance(prompts, str):
            prompts = [prompts]
        if not prompts or any(not p.strip() for p in prompts):
            raise ValueError("At least one nonempty concept is required")
        if not 0 <= threshold <= 1 or not 0 <= mask_threshold <= 1:
            raise ValueError("Thresholds must be between 0 and 1")
        image = image.convert("RGB")
        candidates = []
        for prompt in prompts:
            inputs = self.processor(images=image, text=prompt, return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                outputs = self.model(**inputs)
                result = self.processor.post_process_instance_segmentation(
                    outputs, threshold=threshold, mask_threshold=mask_threshold,
                    target_sizes=inputs["original_sizes"].tolist()
                )[0]
            for mask, score, box in zip(result["masks"], result["scores"], result["boxes"]):
                m = mask.detach().cpu().numpy().astype(bool)
                if m.shape != (image.height, image.width):
                    raise RuntimeError("Unexpected SAM 3 mask shape: " + str(m.shape))
                candidates.append({"mask": m, "confidence": float(score.item()),
                                   "box": box.detach().cpu().tolist(), "prompt": prompt})
        return candidates

def save_mask(path, mask):
    Image.fromarray(np.asarray(mask, dtype=np.uint8)*255).save(path)

def save_overlay(path, image, mask):
    arr = np.asarray(image.convert("RGB")).copy()
    arr[mask] = (.60*arr[mask] + .40*np.array([0, 255, 80])).astype(np.uint8)
    border = mask & ~ndi.binary_erosion(mask, border_value=1)
    arr[border] = [255, 50, 50]
    Image.fromarray(arr).save(path)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", required=True, help="Original LQ RGB image")
    p.add_argument("--text", action="append", required=True, help="Short concept; repeat for alternative prompts")
    p.add_argument("--depth", help="Optional aligned depth image or .npy")
    p.add_argument("--depth-weight", type=float, default=.25)
    p.add_argument("--threshold", type=float, default=.5)
    p.add_argument("--mask-threshold", type=float, default=.5)
    p.add_argument("--min-area", type=float, default=.0005)
    p.add_argument("--max-area", type=float, default=.95)
    p.add_argument("--select", choices=["best", "union"], default="best")
    p.add_argument("--index", type=int, help="Choose one ranked candidate (0-based)")
    p.add_argument("--model", default="facebook/sam3", help="Hub model ID or local SAM 3 directory")
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default="text_outputs")
    args = p.parse_args()
    if args.select == "union" and len(args.text) != 1:
        p.error("Union requires a single concept prompt to avoid mixing distinct concepts")
    image = Image.open(args.image).convert("RGB")
    edges = depth_edges(args.depth, (image.height, image.width)) if args.depth else None
    dest = Path(args.out)
    if dest.exists() and any(dest.iterdir()):
        p.error("Output directory must be empty; use a new --out for each run")
    model = TextSegmenter(args.model, args.device)
    candidates = model.predict(image, args.text, args.threshold, args.mask_threshold)
    ranked = rank_candidates(candidates, edges, args.depth_weight, args.min_area, args.max_area)
    mask = select_mask(ranked, args.select, args.index)
    dest.mkdir(parents=True, exist_ok=True)
    details = []
    for i, item in enumerate(ranked):
        name = f"candidate_{i:03d}.png"
        save_mask(dest/name, item["mask"])
        save_overlay(dest/f"overlay_{i:03d}.png", image, item["mask"])
        details.append(dict({k: v for k,v in item.items() if k != "mask"}, index=i, file=name))
    metadata = {"status": "ok" if mask is not None else "no_match",
                "raw_count": len(candidates), "candidate_count": len(ranked),
                "depth_used": edges is not None, "config": vars(args), "candidates": details}
    (dest/"results.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    if mask is None:
        print("No valid mask. No restoration mask written. Check results.json or adjust prompts/thresholds.")
        return 2
    save_mask(dest/"mask.png", mask)
    save_overlay(dest/"overlay.png", image, mask)
    print(f"Saved {len(ranked)} candidates and selected mask to {dest}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
