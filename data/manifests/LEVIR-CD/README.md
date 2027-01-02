# LEVIR-CD manifest

The three official archives and extracted layout are stored under `data/raw/LEVIR-CD` (excluded from Git because their combined size is about 2.5 GB). `download_log.json` records the provider URLs, byte counts, SHA-256 values, and extraction command, and the active data root is supplied through `--data-root` in each run configuration.

`prepare_levir_layout.py` creates the project layout from the extracted official splits. It uses hard links when possible, so `data/raw/LEVIR-CD/A`, `B`, and `label` do not duplicate image bytes on the same filesystem. The generated `list/*.txt` files retain the official train, validation, and test partitions.
