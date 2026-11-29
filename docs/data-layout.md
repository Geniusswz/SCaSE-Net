# Data preparation

This guide shows how to turn single-tooth exports into the files SCaSE-Net
uses. The model takes 8,192 points per tooth, each with normalized
coordinates and a CBCT intensity. A feature cache stores the original-image
neighborhood features, heat kernel signature (HKS), and thin-structure mask
used during training and evaluation.

To get started, you'll need **single-tooth exports** from your authorized
copy of the dataset. Download information is available from the
[Pulpy3D](https://ditto.ing.unimore.it/pulpy3d/) and
[ToothFairy3](https://ditto.ing.unimore.it/toothfairy3/) providers.

## Pulpy3D

You can organize the dense NPZ export and the study split CSVs as shown
below. Replace `<sample_id>` with the corresponding ID from your metadata.

```text
data/
├── pulpy-rois/
│   ├── dataset_summary.json
│   └── vis_npz/
│       └── <sample_id>.npz
└── pulpy-splits/
    ├── fold_0_train.csv
    ├── fold_0_val.csv
    ├── fold_0_test.csv
    └── corresponding files for folds 1–4
```

Each NPZ supplies `xyz_norm_full`, `intensity_full`, `label_full`,
`sample_id`, and `parent_case_id`. The metadata list and the split CSVs
use the same sample IDs, source-group IDs, and row indices. The metadata
also records the full voxel and pulp counts, the image path, crop bounds,
spacing, coordinate normalization, and intensity normalization for each
tooth.

```sh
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

For ToothFairy3 S, the layout below shows how to arrange the source metadata
and dense image and label crops for each split. The builder uses the
ToothFairy3 archive to recover any pulp voxels outside a single-tooth crop.

```text
data/
├── tf3-source/
│   ├── sample_metadata.json
│   ├── case_split_plan.json
│   └── splits/
│       ├── fold_0_train.csv
│       ├── fold_0_val.csv
│       └── fold_0_test.csv
├── tf3-dense/
│   ├── imagesTr/ and labelsTr/
│   ├── imagesVal/ and labelsVal/
│   └── imagesTs/ and labelsTs/
└── toothfairy3.zip
```

Dense image names use `<sample_id>_0000.nii.gz`. Dense label names use
`<sample_id>.nii.gz`. For crop repairs, the ZIP must contain
`imagesTr/<parent_case_id>_0000.nii.gz` and
`labelsTr/<parent_case_id>.nii.gz` at its root.

```sh
python scripts/build_all_pulp_dataset.py \
  data/tf3-source data/tf3-dense data/toothfairy3.zip data/tf3-fixed

python -m scase.precompute \
  --points data/tf3-fixed/toothfairy3_S_all_pulp_8192.h5 \
  --metadata data/tf3-fixed/sample_metadata.json \
  --toothfairy-dense data/tf3-dense \
  --output work/toothfairy-features
```

The builder saves repaired crops in `data/tf3-fixed/corrected_dense/` when
applicable. Pass `data/tf3-fixed/splits` to `--splits` and
`work/toothfairy-features` to `--features` when training.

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
