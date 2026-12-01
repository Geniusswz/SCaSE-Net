<h1 align="center">SCaSE-Net</h1>
<p align="center"><strong>Beyond Point Attributes</strong><br>
RASIE: An Original-Image-Anchored Relational–Spectral Unified Representation for Low-Contrast Pulp Segmentation</p>
<p align="center">
  <a href="#method">Method</a> ·
  <a href="#results">Results</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/data-layout.md">Data preparation</a> ·
  <a href="#train-and-evaluate">Training</a> ·
  <a href="#related-projects">Related projects</a>
</p>

Thank you for your interest in SCaSE-Net. We share the implementation,
experiment settings, and summary results here to help you explore the method
and reproduce the reported comparisons.

## Method

SCaSE-Net predicts whether each sampled position inside a tooth belongs to pulp
or background. Its unified relational, spectral, and image embedding (RASIE)
uses the original cone-beam computed tomography (CBCT) voxel index to align
three types of information at that position: spatial and intensity differences
between neighbors, multiscale graph connectivity, and the source CBCT neighborhood.

![SCaSE-Net architecture with single-tooth preprocessing, parallel local and spectral encoding, and point–voxel segmentation](docs/assets/paper_fig02_architecture.png)

*Paper Figure 2. Overview of SCaSE-Net and the two paths for the shared CBCT neighborhood features.*
[PDF figure](docs/assets/paper_fig02_architecture.pdf)

The heat kernel signature (HKS) captures graph connections over several
diffusion times. A shared CBCT encoder supplies neighborhood features at the
backbone input through the $P_0$ projection and again before classification
through $P_c$. The second path supplies the image condition used by conditional
feature fusion (CNF) to adjust the backbone output. [Model source](scase/model.py)

<details>
<summary><strong>See the three encoders in detail</strong></summary>

![Local spatial–intensity relations, HKS graph encoding, CBCT neighborhood encoding, and their integration with the backbone and CNF](docs/assets/paper_fig03_encoding.png)

*Paper Figure 3. Local relations, multiscale HKS, and source CBCT neighborhood encoding.*
[PDF figure](docs/assets/paper_fig03_encoding.pdf)

</details>

## Results

| Dataset | Mean Dice | Evaluation |
| --- | ---: | --- |
| Pulpy3D | **89.70%** | Five source-grouped folds |
| ToothFairy3 S | **96.60%** | One held-out fold |

On Pulpy3D fold 0, replacing the Fourier coordinate encoding with HKS at the
same feature width increased Dice by **2.45 percentage points**. In a separate
comparison, using the original CBCT neighborhood in place of the center
intensity increased thin-structure recall by **2.90 percentage points**.

> **Evaluation scope.** These results measure per-point classification on fixed
> tooth samples. Reference annotations were used to retain all pulp points
> when constructing the samples, including in the test split.

<details>
<summary><strong>Table 2 · RASIE image-code paths on Pulpy3D fold 0</strong></summary>

| Image-code paths | Dice | IoU | Thin-structure recall | False-positive points per tooth |
| --- | ---: | ---: | ---: | ---: |
| Both paths | **0.8896** | **0.8274** | 0.8513 | **31.38** |
| $P_0$ only (backbone input) | 0.8831 | 0.8211 | **0.8598** | 34.09 |
| $P_c$ only (CNF) | 0.8823 | 0.8202 | 0.8470 | 33.20 |
| Both paths disabled (auxiliary loss only) | 0.8820 | 0.8199 | 0.8440 | 35.50 |

All four configurations used the same sampled points, training budget, and
validation threshold selection rule. The full configuration had the highest
Dice and fewest false positives among the four. The backbone-input path alone
had the highest thin-structure recall. [Download the scores](results/rq1_image_code_paths.csv)

</details>

![Paired differences between SCaSE-Net and the two representation controls for Dice, thin-structure recall, and normalized ASSD](docs/assets/paper_fig07_rq2.png)

*Paper Figure 7. Paired differences on Pulpy3D fold 0 with 95% confidence intervals from source-group resampling.*
[PDF figure](docs/assets/paper_fig07_rq2.pdf)

<details>
<summary><strong>Table 3 · Pulpy3D fold-0 representation controls</strong></summary>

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
| **RQ1** · Overall comparison and image-code paths | [Main results](results/rq1_main.json) · [Baseline settings](configs/README.md) · [Image-code paths](results/rq1_image_code_paths.csv) |
| **RQ2** · Which evidence helps? | [Table 3 and paired estimates](results/rq2_table2.json) · [Parameter scan](results/rq2_sensitivity.json) |
| **RQ3** · What changes across ablations? | [Five-fold ablations](results/rq3_ablation.json) · [Matched validation-recall comparison](results/rq3_matched_recall.json) |
| **Supplement** · How do coverage and classification contribute under uniform sampling? | [Pulpy3D fold-0 protocol, results, and reproduction command](experiments/pulpy3d_fold0_uniform_sampling/README.md) · [Supplementary figure](experiments/pulpy3d_fold0_uniform_sampling/supplementary_figure.png) |

In the [fold-0 uniform-sampling experiment](experiments/pulpy3d_fold0_uniform_sampling/README.md),
both models used the same five draws from ROIs defined by reference pulp
instances. SCaSE-Net improved recall of sampled thin structures by **1.92
percentage points** and reduced background false positives by **3.70 points
per tooth** relative to PVCNN, using tooth-weighted averages.

## Quick start

| If you'd like to… | Start here |
| --- | --- |
| Check the representation-control results | Generate Table 3 with the Python command below. |
| Regenerate the RQ2 plots | Use the Matplotlib commands below. |
| Run the experiments on your copy of the data | [Prepare the input files](docs/data-layout.md), then [train and evaluate](#train-and-evaluate). |
| Find a model or its settings | Browse the [repository map](#repository-map) or [compare the variants](#model-variants-and-validation). |

With Python 3.9 or later, you can generate Table 3 from the archived results
by running either command in the repository root. The Markdown output
includes the paired 95% intervals from resampling source groups.

```sh
python scripts/reproduce_table2.py
python scripts/reproduce_table2.py --format csv
```

The following commands generate the RQ2 paired comparison and sensitivity
plots.

```sh
python -m pip install matplotlib
python scripts/plot_rq2.py
```

The plots are saved as PDF and PNG files in `work/rq2-figures/`.
You can set `--output` to save them elsewhere.

## Data and evaluation protocol

The [Pulpy3D](https://ditto.ing.unimore.it/pulpy3d/) and
[ToothFairy3](https://ditto.ing.unimore.it/toothfairy3/) providers explain
how to request dataset access. When running the experiments, please keep
your data, identifiers, predictions, and checkpoints in local working
directories.

The [data preparation guide](docs/data-layout.md) includes commands that
build single-tooth regions from the source scans. ToothFairy3 S fold 0 is
regenerated from the study's selection rule and seed. For Pulpy3D, the
original five-fold CSVs are retained by the authors. Requests for these
files can be directed to the corresponding author, subject to the dataset
terms. The repository includes aggregate partition sizes and fingerprints
so you can [check that your local splits match](docs/data-layout.md#check-the-study-partitions).

For each tooth ROI, the study retained all annotated pulp voxels and sampled
background voxels to fill a fixed 8,192-point budget. This reference-assisted
selection was applied to training, validation, and test, with identical point
positions across the compared configurations. Source groups were kept
disjoint between training, validation, and test. These scores measure
classification conditional on the supplied point set. For a clinical or
label-free CBCT workflow, sampling and pulp coverage require separate
evaluation.

The training pipeline uses the files below.

| Input | Format |
| --- | --- |
| Fixed point file | HDF5 with `data` shaped `[M, 8192, 4]` (normalized crop xyz, normalized center intensity) and `label` shaped `[M, 8192]` (background 0, pulp 1). |
| Tooth metadata | JSON list in HDF5 order. For Pulpy3D, the fields are `sample_id`, `parent_case_id`, `image_path`, `bbox_min`, `bbox_max`, `spacing`, `center`, `scale`, `clip_p1`, `clip_p99`, `intensity_mu`, `intensity_sigma`, and `num_full_pulp`. The crop maximum is exclusive. For ToothFairy3 S, use `sample_metadata.json` emitted by its builder. |
| Source-group splits | `fold_0_train.csv`, `fold_0_val.csv`, and `fold_0_test.csv` (replace 0 for other folds), with `sample_idx`, `sample_id`, and `parent_case_id`. Use the study partitions for a direct numerical comparison. |
| Original scans | NIfTI volumes in the grid used to define the crop bounds and point-to-voxel coordinates. |

The point builders turn the dense single-tooth regions into the HDF5 files
used for training and evaluation. The
[data preparation guide](docs/data-layout.md) provides both stages.

## Train and evaluate

### Install the dependencies

Training requires Linux, Python 3.9 or 3.10, CUDA-enabled PyTorch, a C++
compiler, and a matching CUDA toolkit. Once your environment is ready,
install the pinned numerical dependencies and check out the official
[PVCNN](https://github.com/mit-han-lab/pvcnn) backbone at the version below.
[`requirements.txt`](requirements.txt)

```sh
python -m pip install -r requirements.txt
git clone https://github.com/mit-han-lab/pvcnn.git pvcnn
git -C pvcnn checkout 476715b113f9c119f88003729bc6475285f78819
```

If you already have the matching PVCNN checkout, you can set `PVCNN_ROOT`
to its directory. Each point dataset and HKS configuration needs its own
feature cache.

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

If the metadata paths point to another machine, you can set `--image-root`
to your local root. When the old path includes extra directories,
`--strip-image-parts` removes that many components after the original root.
The example uses the recorded full-model threshold for fold 0. For a new
training run, use the threshold saved in that run's `threshold.json`.

### Run the ToothFairy3 S comparison

Once the builder has created the HDF5 file, the command below precomputes
features from the dense single-tooth regions.

```sh
python -m scase.precompute \
  --points data/tf3-fixed/toothfairy3_S_all_pulp_8192.h5 \
  --metadata data/tf3-fixed/sample_metadata.json \
  --toothfairy-dense data/tf3-rois/dense \
  --output work/toothfairy-features
```

`data/tf3-rois/dense/` contains `imagesTr/` and `labelsTr/` for training,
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
| [`scripts/`](scripts/) | Export tooth ROIs, build point datasets, check study splits, and reproduce tables and plots |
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

We thank the teams behind these projects for making their datasets and
implementations available. If you use any of these resources, please cite
the corresponding original work. You can also cite a specific commit to
identify the version of SCaSE-Net used in your experiments.
[SCaSE-Net commit history](https://github.com/Geniusswz/SCaSE-Net/commits/main/)
