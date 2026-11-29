# Pulpy3D fold 0 under uniform within-ROI sampling

This supplementary comparison asks how much pulp can be recovered from the same
randomly sampled positions and whether SCaSE-Net classifies those positions
better than PVCNN. It uses the held-out groups of the original Pulpy3D fold 0.
The main paper comparisons use a separate protocol that retains all annotated
pulp points.

## ROI, sampling, and model fitting

The box for each single-tooth sample was built from its FDI-coded **reference
pulp instance** in `gt_instance.nii.gz`, expanded by eight voxels along each
axis, and clipped to the CBCT bounds. The filename contains an instance label,
and the [dataset authors identify it as pulp instance segmentation](https://github.com/mahmoudgamal0/Pulpy3D#dataset).
Thus the reference pulp annotation supplies the ROI location. The experiment
evaluates uniform sampling and point classification given that location.

After fixing each box, we drew 8,192 voxel positions uniformly across the box
without a pulp or background quota. Sampling was without replacement when the
box contained at least 8,192 voxels. For smaller boxes, all available positions
were retained and uniformly sampled repeats filled the budget. Targets came
from the matched pulp reference. The two models used identical indices, a fixed
draw for training and validation, and five paired test draws (seeds 42–46).
Pulp and thin-structure coverage use unique sampled voxels.

| Split | Unique teeth | Source groups |
| --- | ---: | ---: |
| Training | 1,296 | 112 |
| Validation | 109 | 7 |
| Test | 347 | 30 |

Of the 558 original test records, 371 were matched to the pulp-instance labels
and merged into 347 unique teeth. The 187 other records comprise 147 with no
overlap, 36 with a missing instance file, 3 with an empty instance mask, and 1
with less than half its reference voxels inside the best-overlapping instance.
This comparison describes the resulting matched subset.

Each model was initialized from scratch and trained for 30 epochs with seed 42,
batch size 4, AdamW (learning rate `2e-4`, weight decay `0.05`), cosine decay to
`1e-6`, and gradient clipping at 5. The voxel coordinates and CBCT intensities
were normalized within the fixed box. SCaSE-Net used `K=8`, eight HKS channels
and its original local evidence loss with weight `0.15`. The primary loss in
both models was cross-entropy plus foreground Dice loss. Checkpoints were
selected by the validation score `0.7 × Dice + 0.3 × IoU` at threshold `0.30`.
For each selected checkpoint, the same validation score was maximized over
thresholds `0.10` to `0.50` in steps of `0.05`. The resulting test thresholds
were `0.45` for PVCNN and `0.30` for SCaSE-Net.

Intensity was clipped to the 1st and 99th percentiles and standardized using
the full crop. The coordinate origin was the center of the box and the scale
was its half-diagonal in the scan coordinate system. `K=8` applies to the
local relationship branch. HKS uses a 16-neighbor graph and eight diffusion
times. For the thin-structure reference, a foreground voxel is counted as
thin if the maximum Euclidean distance-to-background value in its `5 × 5 × 5`
voxel neighborhood is at most 1.5 voxels, computed within each original
reference component crop.

## Results

![Fold-0 supplementary figure showing the CBCT and predictions for tooth 47, per-tooth coverage distributions, and model differences with paired confidence intervals](supplementary_figure.png)

[Download the figure as a PDF](supplementary_figure.pdf) · [Figure caption](figure_caption.txt)

| Metric | PVCNN | SCaSE-Net | SCaSE-Net minus PVCNN [95% CI] |
| --- | ---: | ---: | ---: |
| Pulp sampling coverage | 21.81% | 21.81% | Shared draws |
| Thin-structure sampling coverage | 21.78% | 21.78% | Shared draws |
| Recall of sampled pulp | 85.65% | 85.84% | +0.20 pp [−0.39, +0.70] |
| **Recall of sampled thin structures** | **75.56%** | **77.48%** | **+1.92 pp [+0.93, +2.83]** |
| Sampled-point Dice | 81.78% | 83.55% | +1.77 pp [+1.35, +2.24] |
| Full-ROI recall | 18.91% | 18.77% | −0.14 pp [−0.34, +0.01] |
| Full-ROI Dice | 28.67% | 28.93% | +0.26 pp [+0.16, +0.37] |
| **Background false positives per tooth** | **24.92** | **21.22** | **−3.70 [−5.02, −2.51]** |

The table first averages over the five draws for each tooth and then weights
each tooth equally. Intervals are paired percentile bootstrap intervals from
10,000 resamples of the 30 source groups, with all five draws kept together.
Recall of sampled pulp is conditional on the voxels sampled. Full-ROI metrics
treat unsampled voxels as background predictions. For voxel-pooled estimates,
the identity `full-ROI recall = within-ROI coverage × recall of sampled pulp`
holds. The box included 258,143 of the 258,266 reference pulp voxels in the
matched test subset; the public archive reports coverage with each denominator.

As a favorable illustration selected after evaluation, one mandibular second
molar had more detected thin-structure points and fewer background false
positives with SCaSE-Net in all five draws. In draw 42, thin-structure
detections were 40/54 vs. 45/54, background false positives were 37 vs. 10,
and sampled-point Dice was 87.50% vs. 95.35% (PVCNN vs. SCaSE-Net). This example
is separate from the 347-tooth statistics above.

## Recalculate the reported metrics

```sh
python -m pip install numpy
python experiments/pulpy3d_fold0_uniform_sampling/reproduce.py --verify
```

[`paired_counts.csv`](paired_counts.csv) contains voxel counts using study-local
tooth and source-group numbers. [`aggregate_results.json`](aggregate_results.json)
contains both tooth-weighted and voxel-pooled results and 95% intervals.
[`per_draw.csv`](per_draw.csv) reports each of the five paired draws. The command
recalculates these statistics from counts. Source scans and their annotations
are available from [the Pulpy3D data provider](https://ditto.ing.unimore.it/pulpy3d/).
The training recipe above records the configuration for this supplement.

## Figure data attribution

The illustration uses a cropped, resliced, and contrast-adjusted CBCT image
from the [Pulpy3D dataset and its pulp annotations](https://ditto.ing.unimore.it/pulpy3d/),
introduced by [Gamal, Baraka, and Torki (MICCAI 2024)](https://papers.miccai.org/miccai-2024/088-Paper1419.html).
The original [ToothFairy](https://toothfairy.grand-challenge.org/dataset/) training
CBCT data are available under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
The corresponding source publications are
[Bolelli et al.](https://doi.org/10.1109/TMI.2024.3523096),
[Lumetti et al.](https://doi.org/10.1109/ACCESS.2024.3408629), and
[Cipriano et al.](https://doi.org/10.1109/CVPR52688.2022.02046).
