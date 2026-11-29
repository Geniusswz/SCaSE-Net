# Data preparation

This guide shows how to turn single-tooth exports into the files SCaSE-Net
uses. The model takes 8,192 points per tooth, each with normalized
coordinates and a CBCT intensity. A feature cache stores the original-image
neighborhood features, heat kernel signature (HKS), and thin-structure mask
used during training and evaluation.

Start from your authorized copy of the source scans and annotations.
Download information is available from the
[Pulpy3D](https://ditto.ing.unimore.it/pulpy3d/) and
[ToothFairy3](https://ditto.ing.unimore.it/toothfairy3/) providers.
The commands below create the single-tooth exports on your machine.

## Pulpy3D

Use the Pulpy3D release used in the paper and the original five-fold CSVs.
The authors retain the study partitions. Requests for the CSVs can be
directed to the corresponding author, subject to the dataset terms. The
source case folders contain `data.nii.gz` and `gt_pulp.nii.gz`.

```text
data/
├── pulpy-raw/
│   └── <source_case>/
│       ├── data.nii.gz
│       └── gt_pulp.nii.gz
└── pulpy-splits/
    ├── fold_0_train.csv
    ├── fold_0_val.csv
    ├── fold_0_test.csv
    └── corresponding files for folds 1–4
```

The ROI exporter uses the pulp components and the original study row order.
It writes `vis_npz/<sample_id>.npz` and the crop and normalization metadata
needed by the point builder.

```sh
python scripts/check_study_splits.py pulpy3d data/pulpy-splits

python scripts/prepare_pulpy3d_rois.py data/pulpy-raw data/pulpy-rois \
  --splits data/pulpy-splits

python scripts/build_pulpy3d_all_pulp.py data/pulpy-rois data/pulpy-fixed \
  --splits data/pulpy-splits

python -m scase.precompute \
  --points data/pulpy-fixed/pulpy_2class_train.h5 \
  --metadata data/pulpy-fixed/dataset_summary.json \
  --output work/pulpy-features
```

The builder creates `data/pulpy-fixed/` with the point HDF5, metadata,
splits, and `quality_check.json`. For training, set `--splits` to
`data/pulpy-fixed/splits`. The precompute command finds NIfTI volumes using
the paths in the metadata. If those paths refer to another machine, you can
adjust them with `--image-root` and, when needed, `--strip-image-parts`.

## ToothFairy3 S

The source ZIP comes from the public ToothFairy3 release used in the study.
The study's held-out split is drawn from Set S in that release. It uses a
fixed case order and seed 42 to select 35 training groups, 5 validation
groups, and 10 test groups.

```sh
python scripts/prepare_toothfairy3_rois.py data/toothfairy3.zip data/tf3-rois
python scripts/check_study_splits.py toothfairy3s data/tf3-rois/source/splits
```

The exporter writes the metadata and dense crops below. The point builder
then uses the original ZIP to recover any reference pulp voxels outside a
single-tooth crop.

```text
data/tf3-rois/
├── source/
│   ├── sample_metadata.json
│   ├── case_split_plan.json
│   └── splits/
│       ├── fold_0_train.csv
│       ├── fold_0_val.csv
│       └── fold_0_test.csv
└── dense/
    ├── imagesTr/ and labelsTr/
    ├── imagesVal/ and labelsVal/
    └── imagesTs/ and labelsTs/
```

Dense image names use `<sample_id>_0000.nii.gz`. Dense label names use
`<sample_id>.nii.gz`. For crop repairs, the ZIP must contain
`imagesTr/<parent_case_id>_0000.nii.gz` and
`labelsTr/<parent_case_id>.nii.gz` at its root.

```sh
python scripts/build_all_pulp_dataset.py \
  data/tf3-rois/source data/tf3-rois/dense data/toothfairy3.zip data/tf3-fixed

python -m scase.precompute \
  --points data/tf3-fixed/toothfairy3_S_all_pulp_8192.h5 \
  --metadata data/tf3-fixed/sample_metadata.json \
  --toothfairy-dense data/tf3-rois/dense \
  --output work/toothfairy-features
```

The builder saves repaired crops in `data/tf3-fixed/corrected_dense/` when
applicable. Pass `data/tf3-fixed/splits` to `--splits` and
`work/toothfairy-features` to `--features` when training.

## Check the study partitions

[`results/study_splits.json`](../results/study_splits.json) records tooth
and source-group counts and SHA-256 fingerprints of the ordered split records.
The check command verifies the original assignments while allowing the same
CSV files to use different line endings on different systems.

## Experiment inputs

| Input | Expected layout |
| --- | --- |
| Point HDF5 | `data[M,8192,4]` contains xyz and intensity. `label[M,8192]` contains pulp (1) or background (0). ToothFairy3 S adds `voxel_index[M,8192,3]`. |
| Metadata | JSON list in HDF5 order with the source-group and sample IDs. |
| Split folder | The three fold CSVs use `sample_idx`, `sample_id`, and `parent_case_id`. The ToothFairy3 S builder also reads `fdi` from the source split files. |
| Feature cache | `<sample_idx>.npz` contains `context[8192,19]`, `hks[8192,8]` in the main configuration, and `thin[8192]`. |

The study retains all annotated pulp points before adding background, including
for validation and testing. Train, validation, and test use disjoint source
groups within each fold. Comparing with the archived scores requires the same
dataset versions and partitions. Use a new cache directory when the
underlying data or HKS setting changes.

Once the point files, cache, and splits are ready, you can continue with
the [training and evaluation commands](../README.md#train-and-evaluate).
