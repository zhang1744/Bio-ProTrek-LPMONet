# Data notes

## Primary LPMO dataset

The files below contain the primary LPMO dataset and frozen split used for the main experiments (M9 held-out test set: 1 false positive, 3 false negatives, MCC 0.9929, AUROC 0.9988).

| File | Contents |
| --- | --- |
| [dataset_splits.csv](dataset_splits.csv) | The frozen split: sequence, accession(s), label, pair ID, group, split and fold for each record. |
| [LPMO_balanced_7838.fasta](LPMO_balanced_7838.fasta) | The same 7,838 sequences, keyed by `seq_id`. |
| [Additional_file_1.csv](Additional_file_1.csv) | Accessions, labels, lengths and sequence hashes. `Record_ID` corresponds to `seq_id`. |
| [heldout_predictions.csv](heldout_predictions.csv) | Frozen M9 probabilities and labels for the 1,120 test records. Join to the split by `seq_id`. |

### Frozen split

| Subset | Sequences | LPMO (`1`) | Non-LPMO (`0`) | Distinct `group_id` values | Median length (aa) | `fold` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development (`dev`) | 6,718 | 3,359 | 3,359 | 2,949 | 348 | 0–4 |
| Test (`test`) | 1,120 | 560 | 560 | 490 | 375.5 | −1 |
| Total | 7,838 | 3,919 | 3,919 | 3,439 | 352 | — |

No `group_id` spans development and test sets or multiple development folds. M9 predicts an LPMO when `m9_prob >= 0.5`; AUROC is computed from the unthresholded probabilities.

### Reuse and verification

Use the supplied split for the main experiments. The optional [split script](../src/00_prepare_dataset_and_splits.py) writes a **new** partition under `tmp/`; it does not reproduce or overwrite the frozen split. New training runs can differ from the frozen predictions. Structure files and feature caches are not bundled.

[SHA256SUMS](SHA256SUMS) lists the SHA-256 digests of the four files as stored in Git (LF line endings). With an LF checkout, run `sha256sum -c SHA256SUMS` from the `data/` directory. The per-sequence hashes in Additional file 1 instead cover only the amino acid string, excluding headers, whitespace and line breaks.

Additional file 1 credits the original records by accession: [NCBI Protein](https://www.ncbi.nlm.nih.gov/protein/) and [UniProtKB](https://www.uniprot.org/) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

## External benchmarks

- **PreDSLpmo v2.0** — Ramesh et al. [13], [paper](https://doi.org/10.1101/2025.06.05.658061). [Index](external/predslpmo_index.csv) of 1183 unique sequences with lengths, hashes, labels, original classes and M9 probabilities. The upstream CSV is not redistributed. To recover the indexed subset, match the sequence SHA-256 hashes and class labels against the [archived source](https://github.com/raghuyennamalli/PreDSLpmo_v2/blob/cd37166921b079bc3053df7ababb7c1b98beacb4/Data/Sequence%20based/independent_set.csv), not the newer FASTA directory.
- **LPMO_classifier v2** — Ragothaman Yennamalli, [Zenodo](https://doi.org/10.5281/zenodo.15748573), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) [53]. The [derived table](external/lpmo_classifier.csv) contains 2,184 structure records, including source filenames, sequences, sequence hashes and M9 probabilities. A sequence can occur in more than one structure. Coordinates are available from Zenodo.

### LPMO_classifier v2: labels for Table 5 and Fig. 4

Use `true_lpmo` for the manuscript evaluation (1 = LPMO, 0 = non-LPMO). The `label` column preserves the source file grouping (1 = `pos`, 0 = `neg`), not the LPMO identification target. The two columns refer to different tasks. Predict an LPMO when `m9_prob >= 0.5`.

| Cohort | Source groups (`label` 1 / 0) | Evaluation classes (`true_lpmo` 1 / 0) |
| --- | ---: | ---: |
| X-ray/DALI (`xray_crys`) | 100 / 95 | 147 / 48 |
| AlphaFold2 (`af2_ind`) | 1,472 / 517 | 1,989 / 0 |

- **X-ray/DALI:** The evaluation labels come from `zenodo_xray_crys_195_verified.csv`, matched by `seq_id`, source filename and sequence hash. The 100 source positives and 47 of the 95 source negatives were evaluated as LPMOs. Filter `label == 0` and `true_lpmo == 1` within this cohort to identify those 47 records. The in-range subset uses `200 <= length <= 800` (133 structures).
- **AlphaFold2:** The source groups reflect substrate categories (cellulolytic and chitinolytic). Both groups were treated as LPMO catalytic domains in the positive-only stress test. Report recall for this cohort, not specificity, MCC or AUROC.

## Other Bio-ProTrek-Net benchmarks

The five cross-task datasets are referenced, not bundled. See the original studies for [XUAMP](https://doi.org/10.1093/bib/bbab083) [59], [DeepVF](https://doi.org/10.1093/bib/bbaa125) [60], [eSOL](https://doi.org/10.1073/pnas.0811922106) [61] and [GraphSol](https://doi.org/10.1186/s13321-021-00488-1) [62], [UniSwiss-Tst](https://doi.org/10.1038/s41467-024-52293-7) [63] and [ProLaTherm Test1](https://doi.org/10.1093/nargab/lqad087) [64].
