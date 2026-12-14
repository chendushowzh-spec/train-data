# Depth-guided subject segmentation

CPU-only research prototype for generating binary restoration masks for Flux2 Klein. No text, semantic model, or new training required.

```bash
pip install -r requirements.txt
python segment.py --depth depth.npy --method all --out outputs
python segment.py --depth depth.npy --blur blur.npy --rgb lq.png --method minimax
```
Depth is assumed near-bright; use --far-bright for the opposite convention. Blur is assumed larger for stronger defocus. Input maps must be aligned. Use raw floating-point .npy where possible; image files are also supported. Optional --foreground and --background accept aligned binary seed masks. RGB is used for overlay only in this version.

Methods: Otsu, three-component GMM, seeded watershed, superpixel geodesic propagation, minimax propagation, and single-linkage RAG candidate hierarchy. Each writes a binary 0/255 mask and diagnostic maps. The RAG candidates are nested bottleneck-cost sublevel sets; its default mask uses competing foreground/background minimax distances. No hole filling is applied.

Automatic seed selection is a heuristic (near and optionally focused foreground; far background), not a guarantee of subject identity. Relative monocular depth may not preserve object boundaries; connected objects, thin parts, and holes can be ambiguous. RAG does not yet fit surfaces or automatically rank candidates by restoration quality. Tune and evaluate on held-out scenes before use. No private training images or model weights are included.

Run smoke tests: `python -m unittest discover -s tests`.

## Text-conditioned baseline

For SAM 3 text prompts with official ModelScope checkpoint downloading and optional depth-based candidate reranking, see [README-text.md](README-text.md). Its dependencies are separate from the CPU-only baseline.
