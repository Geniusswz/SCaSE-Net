# RQ1 baseline settings

The five JSON files contain the saved training arguments for PVCNN, PointNet++,
DGCNN, 3D U-Net, and Point Transformer V3. They include the RQ1 fixed-point
override `use_positive_sampling: false` and retain the original model and
optimization settings. Supply `dataset`, `split_dir`, `fold`, `save_root`,
`save_dir`, and `new_pvcnn_spectral_dir` from your local run. The baseline
runner uses 8,192 input points, 30 epochs, and seed 42. The test runner uses
batch size 2 with four data-loading workers.

The [nnU-Net settings](nnunet.json) describe the separate native-volume
baseline. Each fold fits its fingerprint and plans on its training cases,
uses the supplied validation cases for checkpoint and threshold selection,
then samples the resulting dense pulp probabilities at the common test
points. nnU-Net generates the fold-specific plans from the authorized local data.

These files record the baseline settings. The SCaSE-Net training command in
the main README runs SCaSE-Net and its ablations. The RQ1 aggregate JSON in
[`results/`](../results/) records the comparison scores.
