# Dataset organization

The project uses a manifest-first workflow. Large public datasets are not downloaded during repository setup. `datasets.json` records the source, task family, modalities, expected layout, split policy, and license checkpoint for each benchmark.

## Directory layout

```text
data/
  datasets.json
  checksums.sha256          # generated after download
  raw/<dataset-id>/         # untouched source files
  processed/<dataset-id>/   # deterministic tensors/tiles
  manifests/<dataset-id>/   # scene and patch provenance
```

Raw data must remain immutable. Preprocessing writes to `processed`, and each patch record retains the source scene, bounding box, split, preprocessing version, and checksum. A split is created before patch extraction. Randomly splitting neighboring patches is prohibited.

Large verified archives are stored under `data/raw` (or an external volume mounted at `data/raw`) and extracted into `data/raw/<dataset-id>` and `data/processed/<dataset-id>`. The tracked manifests retain the relative data path, provider URL, byte count, checksum, extraction command, and split status. A downloaded archive without an official or scene-level split remains layout evidence and cannot enter the benchmark table.

## Validation

Run from the repository root:

```bash
python scripts/validate_dataset_layout.py
python scripts/validate_dataset_layout.py --dataset LEVIR-CD
```

The validator checks manifest uniqueness, optional official split-list overlap, and `checksums.sha256` when it exists. It deliberately reports a missing raw directory as `manifest_only` rather than treating an un-downloaded benchmark as a successful experiment.

## Input normalization

`src.data.bitemporal.BitemporalChangeDataset` uses a conservative source scale. `uint8` and `uint16` inputs are divided by 255 and 65535 respectively. Other integer dtypes and floating-point sources outside `[-1, 1]` must pass an explicit `input_scale`. Optional per-channel mean and standard deviation are applied after that scale. This avoids silently treating 32-bit sensor values as 8-bit RGB. The same statistics are applied to both timestamps.

## Download policy

Download only from the official or paper-linked source recorded in the manifest. Before a download, record the URL, date, terms, archive checksum, and extraction command in `data/manifests/<dataset-id>/download_log.json`. Do not place access tokens or private credentials in this repository.
