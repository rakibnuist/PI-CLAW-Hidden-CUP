# Dataset Directory — Real BOP YCB-Video Test Set

This directory hosts the official real-sensor **BOP YCB-Video** RGB-D test set (`data/ycbv_real/`, 12 cluttered tabletop scenes `000048`–`000059`, 900 real `640×480` Asus Xtion Pro Live frames, 10,086 files, `~669 MB`).

Because GitHub limits individual Git blobs to 100 MB, the full archive (`ycbv_real_test.tar.gz`) and the `1.2 GB` training tensor (`wm_data_v7_1.pt`) are hosted in **GitHub Release `v7.1`**:

```bash
bash scripts/download_release_data.sh
```

The script automatically downloads both assets, verifies their SHA-256 checksums against `SHA256SUMS.txt`, extracts `data/ycbv_real/`, and places `wm_data.pt` at `v7/kaggle_outputs_v7_1/checkpoints_v7_full_seed42/wm_data.pt`.
