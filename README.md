# Bio-ProTrek-LPMONet

This repository contains the code and data for *Bio-ProTrek-LPMONet: a multimodal model with dual-scale biological priors for identifying lytic polysaccharide monooxygenases*.

## Experimental dataset

Use the [frozen split](data/dataset_splits.csv) and [M9 predictions](data/heldout_predictions.csv) to reproduce the reported test-set scores. The split contains 6,718 development sequences and 1,120 test sequences.

See the [data notes](data/README.md#primary-lpmo-dataset) for split statistics, group counts, and the scoring threshold.

- [Sequences (FASTA)](data/LPMO_balanced_7838.fasta)
- [Accessions, labels and sequence hashes (Additional file 1)](data/Additional_file_1.csv)
- [SHA-256 checksums for the four primary data files](data/SHA256SUMS)
- [External benchmarks and evaluation labels](data/README.md#external-benchmarks)

The [optional split script](src/00_prepare_dataset_and_splits.py) generates a new partition. It does not recreate the frozen split.
