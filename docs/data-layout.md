# Data preparation

SCaSE-Net takes a fixed set of 8,192 points from each single-tooth region.
Each point contains normalized coordinates and a CBCT intensity. A feature
cache adds the original-image neighborhood, heat kernel signature (HKS),
and the thin-structure mask used for training and evaluation.

Both builders expect **single-tooth exports** prepared from authorized local
copies of the datasets. Obtain the source volumes and annotations from the
[Pulpy3D](https://ditto.ing.unimore.it/pulpy3d/) and
[ToothFairy3](https://ditto.ing.unimore.it/toothfairy3/) providers.

## Pulpy3D

Place the dense NPZ export and the study split CSVs in separate directories.
The tree below shows an example. Names in angle brackets describe a sample ID.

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
must agree on the sample IDs, source-group IDs, and row indices. The metadata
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
splits, and `quality_check.json`. Use `data/pulpy-fixed/splits` for
`--splits` at training time. The precompute command loads the NIfTI volumes
at the paths in the metadata. Use `--image-root` and, when appropriate,
`--strip-image-parts` to rebase those paths on a different machine.

## ToothFairy3 S

Prepare the single-tooth source metadata and the dense image and label crops
for each partition. The builder uses the ToothFairy3 archive to repair
single-tooth crops with pulp voxels outside the original crop.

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

## The files consumed by an experiment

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

Go to the [training and evaluation commands](../README.md#train-and-evaluate)
once the point files, cache, and splits are ready.
