# SCaSE-Net

SCaSE-Net classifies sampled positions inside a tooth as pulp or background. The
model combines spatial and intensity differences between neighboring points,
multi-scale graph connectivity encoded by heat kernel signatures (HKS), and
descriptors taken from the original cone-beam CT (CBCT) around each point.
The CBCT descriptors contribute to both the initial point representation and
the conditioning step before classification.

## Check the paper's Table 2

Run this from the repository root with Python 3.9 or later.

```sh
python scripts/reproduce_table2.py
python scripts/reproduce_table2.py --format csv
```

The script renders the archived Pulpy3D fold-0 results from
[`results/rq2_table2.json`](results/rq2_table2.json), including the paired
source-group bootstrap intervals in the Markdown output. The runs used
1,981 training, 248 validation, and 558 test teeth. The manuscript's primary
distances (HD95 and ASSD) are defined on normalized point coordinates.

| Configuration | Dice | IoU | Precision | Recall | HD95 | ASSD | Thin recall | FP/tooth |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fourier coordinates | 0.8650 | 0.8020 | 0.8569 | 0.8957 | 0.0581 | 0.0135 | 0.8528 | 37.97 |
| Center intensity | 0.8619 | 0.7966 | 0.8647 | 0.8851 | 0.0701 | 0.0150 | 0.8223 | 34.88 |
| SCaSE-Net | 0.8896 | 0.8274 | 0.8904 | 0.9037 | 0.0448 | 0.0071 | 0.8513 | 31.38 |

The [results directory](results/) also records the RQ1 aggregate comparisons
on Pulpy3D (five folds) and ToothFairy3 S (one fold), the RQ2 parameter
scan, and the RQ3 Pulpy3D ablations (five folds plus the fold-0 matched
validation-recall comparison). Use [`scripts/plot_rq2.py`](scripts/plot_rq2.py)
to plot the archived RQ2 contrasts and sensitivity scan. See the
[baseline configuration guide](configs/README.md) for the RQ1 settings.

```sh
python -m pip install matplotlib
python scripts/plot_rq2.py
```

The plotting command writes PDF and PNG figures to `work/rq2-figures/`.
Use `--output` to specify another directory.

## Data and evaluation protocol

Dataset access is managed by the [Pulpy3D](https://ditto.ing.unimore.it/pulpy3d/)
and [ToothFairy3](https://ditto.ing.unimore.it/toothfairy3/) providers. This
repository contains source code and aggregate results. Use your authorized
data copy and keep volumes, identifiers, prediction files, and checkpoints in
local working directories.

For each tooth ROI, the study retained all annotated pulp voxels and sampled
background voxels to fill a fixed 8,192-point budget. This reference-assisted
selection was applied to training, validation, and test, with identical point
positions across the compared configurations. Source groups were kept
disjoint between training, validation, and test. These scores measure
classification conditional on the supplied point set. For a clinical or
label-free CBCT workflow, sampling and pulp coverage require separate
evaluation.

Supply the following inputs to the training pipeline.

| Input | Format |
| --- | --- |
| Fixed point file | HDF5 with `data` shaped `[M, 8192, 4]` (normalized crop xyz, normalized center intensity) and `label` shaped `[M, 8192]` (background 0, pulp 1). |
| Tooth metadata | JSON list in HDF5 order. For Pulpy3D, the fields are `sample_id`, `parent_case_id`, `image_path`, `bbox_min`, `bbox_max`, `spacing`, `center`, `scale`, `clip_p1`, `clip_p99`, `intensity_mu`, `intensity_sigma`, and `num_full_pulp`. The crop maximum is exclusive. For ToothFairy3 S, use `sample_metadata.json` emitted by its builder. |
| Source-group splits | `fold_0_train.csv`, `fold_0_val.csv`, and `fold_0_test.csv` (replace 0 for other folds), with `sample_idx`, `sample_id`, and `parent_case_id`. Use the study partitions for a direct numerical comparison. |
| Original scans | NIfTI volumes in the grid used to define the crop bounds and point-to-voxel coordinates. |

The [Pulpy3D builder](scripts/build_pulpy3d_all_pulp.py) converts the
study's dense per-tooth NPZ export in `vis_npz/` into fixed-point HDF5 inputs
and can transfer an existing split by `sample_id`. The
[ToothFairy3 S builder](scripts/build_all_pulp_dataset.py) takes the
study's dense ROI export, annotations, and split inputs. The builders'
`--help` output specifies the intermediate directory layouts. The dataset
providers' original archives need to be arranged into these ROI layouts
before using the builders.

## Train and evaluate

Use Linux with Python 3.9 or 3.10, a CUDA-enabled PyTorch environment, a C++
compiler and a matching CUDA toolkit for the PVCNN kernels. The numerical
dependencies used for the local checks are pinned in
[`requirements.txt`](requirements.txt). The release uses the official
[PVCNN](https://github.com/mit-han-lab/pvcnn) backbone as an external
dependency.

```sh
python -m pip install -r requirements.txt
git clone https://github.com/mit-han-lab/pvcnn.git pvcnn
git -C pvcnn checkout 476715b113f9c119f88003729bc6475285f78819
```

For a PVCNN checkout elsewhere, set `PVCNN_ROOT` to its directory. Use a new
feature cache for each distinct point dataset or HKS configuration.

```sh
python -m scase.precompute \
  --points data/pulpy_2class_train.h5 --metadata data/dataset_summary.json \
  --output work/pulpy-features

python -m scase.experiment \
  --points data/pulpy_2class_train.h5 --metadata data/dataset_summary.json \
  --splits data/splits --features work/pulpy-features --fold 0 \
  --arms B_RP RS_center B_RS --output work/rq2-fold0

python -m scase.evaluate work/rq2-fold0/B_RS/predictions.npz --threshold 0.45
```

When paths in the metadata refer to the original data machine, use
`--image-root` to rebase them. `--strip-image-parts` drops a specified
number of directory components after the original root. For an independent
retraining, use the threshold from that run's `threshold.json` in the
evaluation command. The example uses the threshold from the stored full-model
fold-0 experiment.

For ToothFairy3 S, precompute features from the dense single-tooth ROIs
and the HDF5 file created by its builder.

```sh
python -m scase.precompute \
  --points data/toothfairy3_S_all_pulp_8192.h5 \
  --metadata data/sample_metadata.json \
  --toothfairy-dense PATH_TO_DENSE_ROIS \
  --output work/toothfairy-features
```

`PATH_TO_DENSE_ROIS` contains `imagesTr/` and `labelsTr/` for training,
`imagesVal/` and `labelsVal/` for validation, and `imagesTs/` and
`labelsTs/` for testing. The command uses `corrected_dense/` next to
`sample_metadata.json` for repaired crops. Use `--toothfairy-corrected`
to specify another location. For training, use the matching point file,
metadata, split files, and `work/toothfairy-features` cache with
`--arms B_RS`.

All configurations share the two CBCT context connections, with the
`RS_center` control retaining just the center-intensity channel at the
same two connections. `B_RP` replaces HKS with eight Fourier coordinate
channels. Use `--arms B B_R B_S B_RS` for the model ablations. The main
setting uses eight structural neighbors, a separate 16-neighbor HKS graph,
and eight HKS diffusion times. The training seed is 42, training lasts 30
epochs, and the spectral projection starts at zero. Checkpoints are selected
by validation `0.7 × Dice + 0.3 × IoU` at threshold 0.30. The classification
threshold is then selected on validation across 0.10–0.50 in steps of 0.05
and applied to the test split. The separate sensitivity scan is archived in
[`results/rq2_sensitivity.json`](results/rq2_sensitivity.json).

The experiment writes checkpoints, validation thresholds, and test
probabilities to the selected local output directory. The evaluator scores
those probabilities on the aligned point set. Results are averaged per
tooth, with thin recall restricted to teeth with thin reference points.
Distance measures include teeth with both reference and predicted pulp
points. The source-group bootstrap resamples whole groups to calculate
intervals for paired differences.
