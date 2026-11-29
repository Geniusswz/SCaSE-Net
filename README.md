<h1 align="center">SCaSE-Net</h1>
<p align="center"><strong>Beyond Point Attributes</strong><br>
Source-Anchored Relational and Spectral Encoding for Low-Contrast Dental Pulp Segmentation</p>
<p align="center">
  <a href="#method">Method</a> ·
  <a href="#results">Results</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/data-layout.md">Data preparation</a> ·
  <a href="#train-and-evaluate">Training</a> ·
  <a href="#related-projects">Related projects</a>
</p>

## Method

SCaSE-Net predicts whether each sampled position inside a tooth belongs to pulp
or background. For each position, it combines the spatial and intensity
differences between neighboring points, the point's connectivity at multiple
scales, and the voxel neighborhood in the original cone-beam CT (CBCT).

![SCaSE-Net architecture with single-tooth preprocessing, parallel local and spectral encoding, and point–voxel segmentation](docs/assets/paper_fig02_architecture.png)

*Paper Figure 2. The dashed paths show where the shared CBCT neighborhood features enter the model.*

The heat kernel signature (HKS) describes the connections around each point
over several diffusion times. The shared CBCT encoder supplies features at the
backbone input and again before classification, where it conditions the
backbone features through CNF. [Model source](scase/model.py)

<details>
<summary><strong>See the three encoders in detail</strong></summary>

![Local spatial–intensity relations, HKS graph encoding, CBCT neighborhood encoding, and their integration with the backbone and CNF](docs/assets/paper_fig03_encoding.png)

*Paper Figure 3. The diagrams show what each encoder reads and how features
from the same sampled position enter the model.*

</details>

## Results

| Dataset | Mean Dice | Evaluation |
| --- | ---: | --- |
| Pulpy3D | **89.70%** | Five source-grouped folds |
| ToothFairy3 S | **96.60%** | One held-out fold |

On Pulpy3D fold 0, HKS improved Dice by **2.45 percentage points** relative
to equally wide Fourier coordinate features. Using the original CBCT
neighborhood in place of the center intensity improved thin-structure
recall by **2.90 percentage points**.

> **Evaluation scope.** These results measure per-point classification on fixed
> tooth samples. Reference annotations were used to retain all pulp points
> when constructing the samples, including in the test split.

![Paired differences between SCaSE-Net and the two representation controls for Dice, thin-structure recall, and normalized ASSD](docs/assets/paper_fig07_rq2.png)

*Paper Figure 7. Paired differences on Pulpy3D fold 0 with 95% confidence intervals from source-group resampling.*

<details>
<summary><strong>Table 2 · Pulpy3D fold-0 representation controls</strong></summary>

The runs used 1,981 training, 248 validation, and 558 test teeth. HD95 and
ASSD are measured on normalized point coordinates.

| Configuration | Dice | IoU | Precision | Recall | HD95 | ASSD | Thin recall | FP/tooth |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fourier coordinates | 0.8650 | 0.8020 | 0.8569 | 0.8957 | 0.0581 | 0.0135 | 0.8528 | 37.97 |
| Center intensity | 0.8619 | 0.7966 | 0.8647 | 0.8851 | 0.0701 | 0.0150 | 0.8223 | 34.88 |
| **SCaSE-Net** | **0.8896** | **0.8274** | **0.8904** | **0.9037** | **0.0448** | **0.0071** | 0.8513 | **31.38** |

</details>

| Question | Files |
| --- | --- |
| **RQ1** · Overall comparison | [Main results](results/rq1_main.json) · [Baseline settings](configs/README.md) |
| **RQ2** · Which evidence helps? | [Table 2 and paired estimates](results/rq2_table2.json) · [Parameter scan](results/rq2_sensitivity.json) |
| **RQ3** · What changes across ablations? | [Five-fold ablations](results/rq3_ablation.json) · [Matched validation-recall comparison](results/rq3_matched_recall.json) |

## Quick start

| I want to… | Start here |
| --- | --- |
| Check the paper's numbers | Run the table command below with Python. |
| Regenerate the RQ2 plots | Install Matplotlib and run the plotting command below. |
| Train on my copy of the study data | [Prepare the input files](docs/data-layout.md), then [train and evaluate](#train-and-evaluate). |
| Inspect a particular model or setting | Open the [repository map](#repository-map) or [compare the variants](#model-variants-and-validation). |

Run from the repository root with Python 3.9 or later. Table 2 is rendered
from the archived results using the Python standard library. Markdown output
includes the paired 95% source-group bootstrap intervals.

```sh
python scripts/reproduce_table2.py
python scripts/reproduce_table2.py --format csv
```

To generate the RQ2 paired comparison and sensitivity plots, install
Matplotlib and run the plotting script.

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

The two builders start from dense single-tooth ROI exports. Follow the
[data preparation guide](docs/data-layout.md) for the two folder layouts,
builder commands, and the files passed to training and evaluation.

## Train and evaluate

### Install the dependencies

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

### Run the Pulpy3D fold-0 comparison

```sh
python -m scase.precompute \
  --points data/pulpy-fixed/pulpy_2class_train.h5 \
  --metadata data/pulpy-fixed/dataset_summary.json \
  --output work/pulpy-features

python -m scase.experiment \
  --points data/pulpy-fixed/pulpy_2class_train.h5 \
  --metadata data/pulpy-fixed/dataset_summary.json \
  --splits data/pulpy-fixed/splits --features work/pulpy-features --fold 0 \
  --arms B_RP RS_center B_RS --output work/rq2-fold0

python -m scase.evaluate work/rq2-fold0/B_RS/predictions.npz --threshold 0.45
```

When paths in the metadata refer to the original data machine, use
`--image-root` to rebase them. `--strip-image-parts` drops a specified
number of directory components after the original root. For an independent
retraining, use the threshold from that run's `threshold.json` in the
evaluation command. The example uses the threshold from the stored full-model
fold-0 experiment.

### Run the ToothFairy3 S comparison

Precompute features from the dense single-tooth ROIs
and the HDF5 file created by its builder.

```sh
python -m scase.precompute \
  --points data/tf3-fixed/toothfairy3_S_all_pulp_8192.h5 \
  --metadata data/tf3-fixed/sample_metadata.json \
  --toothfairy-dense data/tf3-dense \
  --output work/toothfairy-features
```

`data/tf3-dense/` contains `imagesTr/` and `labelsTr/` for training,
`imagesVal/` and `labelsVal/` for validation, and `imagesTs/` and
`labelsTs/` for testing. The command uses `corrected_dense/` next to
`sample_metadata.json` for repaired crops. Use `--toothfairy-corrected`
to specify another location. For training, use the matching point file,
metadata, split files, and `work/toothfairy-features` cache with
`--arms B_RS`.

### Model variants and validation

All configurations share the backbone and the two CBCT context connections.
The names in the first column can be passed to `--arms`.

| Model | Local relations | Graph or position features | CBCT input |
| --- | --- | --- | --- |
| `B_RS` · SCaSE-Net | Yes | HKS | Full neighborhood |
| `B_RP` | Yes | Fourier coordinates | Full neighborhood |
| `RS_center` | Yes | HKS | Center gray value |
| `B` | — | — | Full neighborhood |
| `B_R` | Yes | — | Full neighborhood |
| `B_S` | — | HKS | Full neighborhood |

Use `--arms B B_R B_S B_RS` for the model ablations. The main setting uses
eight structural neighbors, a separate 16-neighbor HKS graph, and eight HKS
diffusion times. The training seed is 42, training lasts 30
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

## Repository map

| Location | Contents |
| --- | --- |
| [`scase/model.py`](scase/model.py) and [`scase/preprocessing.py`](scase/preprocessing.py) | Model definition, graph features, and CBCT descriptors |
| [`scase/experiment.py`](scase/experiment.py) and [`scase/evaluate.py`](scase/evaluate.py) | Train and score the fixed-point experiments |
| [`scripts/`](scripts/) | Build point datasets, render Table 2, and regenerate the RQ2 plots |
| [`configs/`](configs/README.md) | RQ1 baseline settings and their application |
| [`results/`](results/) | Fold-level aggregate metrics, sensitivity results, and paired estimates |

## Related projects

| Project | Role in this study |
| --- | --- |
| [Pulpy3D](https://github.com/mahmoudgamal0/Pulpy3D) · [Dataset access](https://ditto.ing.unimore.it/pulpy3d/) | Dental pulp annotations for the five-fold study |
| [ToothFairy3](https://toothfairy3.grand-challenge.org/) · [Dataset access](https://ditto.ing.unimore.it/toothfairy3/) | Source dataset for the ToothFairy3 S single-tooth evaluation |
| [PVCNN](https://github.com/mit-han-lab/pvcnn) | SCaSE-Net backbone and RQ1 comparison |
| [Point Transformer V3](https://github.com/Pointcept/PointTransformerV3) | RQ1 point-cloud comparison |
| [nnU-Net](https://github.com/MIC-DKFZ/nnUNet) | RQ1 native-volume comparison |

For attribution, cite the upstream work for any datasets or implementations
you reuse. You can reference an exact version of this repository using its
[commit history](https://github.com/Geniusswz/SCaSE-Net/commits/main/).
