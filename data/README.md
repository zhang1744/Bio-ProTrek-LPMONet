# Data notes

## Primary LPMO dataset

`dataset_splits.csv` is the input for all main-experiment scripts. Each row includes the sequence, accession(s), label, pair ID, cluster identifier, split and fold. `dev` uses folds 0–4; `test` uses −1. SHA-256 is calculated over the amino acid string without headers, whitespace or line breaks. Source records are credited by accession in [Additional file 1](Additional_file_1.csv) ([NCBI Protein](https://www.ncbi.nlm.nih.gov/protein/); [UniProtKB](https://www.uniprot.org/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

`00_prepare_dataset_and_splits.py` is optional and writes a **new** split under `tmp/`; it does not reproduce or overwrite the frozen split.

`heldout_predictions.csv` contains frozen M9 probabilities for the 1120 test records. The decision threshold is 0.5. New training runs can differ from the frozen predictions. Structure files and feature caches are not bundled.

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
