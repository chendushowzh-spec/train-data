# Defocus estimation

Run from this directory with Python 3.9+ and 1024 × 1024 inputs. Use `pip install -r requirements.txt`. Only the single-frame estimator requires PyTorch.

## Single image

```sh
python mono.py frame.png --weights models/mono_dense.pt --mask subject.png --out result
```

MeasureNet also accepts mono_densemix.pt. Supply a trusted checkpoint separately. The mask and --tta are optional. Read *_sigma256.png as unsigned 16-bit and divide by 256 for estimated defocus. *_gray.png is a preview and *_support.png is an uncalibrated reliability visualization.

## Ordered focus sweep

```python
from pathlib import Path
from temporal import run
files = sorted(Path("sweep").glob("*.JPG"))
run(files, Path("result"), Path("subject.png"))
```

Use at least 10 frames in consecutive focus order. Sort by acquisition order if filenames are not zero-padded. Pass None for a full-frame mask. Supply a binary mask aligned to the reference frame (zero-based index pick(len(files))). No trained weights are needed for this pipeline.

This standalone adaptation combines the registration, focus peaks, disk reblur regression, monotone focus-axis fit and local surface fitting from the research scripts. The Temporal estimator uses choice.estimate in peak mode, reproduced here in estimate(). Fusion additionally uses the target observation. Even-index frames fit the surface. Outputs cover all frames, so only odd indices are held out from surface fitting. The caller supplies the mask in place of the original segmentation and depth caches. Results can differ from archived experiments.

maps.npz stores unmasked Temporal, Fusion and confidence arrays (N × 256 × 256), valid overlap, mask, focus axis, reference index and output-to-input affine matrices M. Numbered 16-bit PNGs show masked Temporal values at 1024 × 1024 with the same scale factor of 256. Exclude invalid regions using valid. The estimated scale approximates half the blur disk radius in image pixels. It is not calibrated physical depth. Low texture and focus peaks outside the sweep can make estimates unreliable.

Source only. No photographs, datasets, masks, generated maps or checkpoints are included.
