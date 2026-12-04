# Dataset card: segmented malaria-cell images

Prepared: 2026-11-24. Scope: the local dataset version authenticated for this
capstone, not every collection hosted by NLM. This card summarizes existing
evidence; preparing it did not reopen image files, regenerate splits, fit models,
or run inference.

## Purpose and prediction unit

The educational task is binary classification of one already segmented cell
image as `Uninfected` (0) or `Parasitized` (1, the positive class). A cell label
is not a patient diagnosis: infected patients can contribute uninfected cells.
The application is for education and research, not clinical diagnosis or treatment.

Full microscope fields, arbitrary photographs, parasite counts, species
identification, and patient-level diagnosis are outside this task. A decodable
non-cell photograph can still receive a class; upload validation does not establish
that an image is a suitable blood-cell crop.

## Provenance and local version

Source: U.S. National Library of Medicine, Lister Hill National Center for
Biomedical Communications. The [official NLM datasheet](https://lhncbc.nlm.nih.gov/LHC-research/LHC-projects/image-processing/malaria-datasheet.html)
links the single-cell archive and both patient-to-cell mappings. The
[official download index](https://data.lhncbc.nlm.nih.gov/public/Malaria/index.html)
lists `cell_images.zip`, `patientid_cellmapping_parasitized.csv`, and
`patientid_cellmapping_uninfected.csv`. Source pages were checked on 2026-11-24.

The NLM overview displays 193 patients for its thin-smear entry. The project's
local audit resolves the cell/mapping version used here to **200 canonical
patients**. That discrepancy is retained rather than treating an overview count
as the local collection's measured identity. Local counts below come from the
saved audit and the [preserved dataset decisions](specifications/modeling-direction.md#preserved-experimental-decisions).
No broader collection's annotations or patient count are substituted for these
local mappings.

Raw images and mapping CSVs remain local and excluded from Git. Acquisition date
and the original downloaded archive's checksum are not recorded in the saved
audit; the manifest and individual mapping fingerprints identify the local
version. A dataset-specific redistribution license was not verified from the
source pages consulted; this card does not assign one or redistribute the data.

## Composition and labels

| Attribute | Saved audit result |
|---|---:|
| Cell images | 27,558 |
| Parasitized images | 13,779 |
| Uninfected images | 13,779 |
| Canonical patients | 200 |
| Infected-patient cohort | 150 |
| Healthy-control cohort | 50 |
| Connected leakage groups | 200 |
| Corrupt images | 0 |
| Exact-byte duplicate groups/images | 0 / 0 |
| Missing/extra images relative to mappings | 0 / 0 |

The infected-patient cohort occurs in both class mappings; healthy controls occur
only in the uninfected mapping. Consequently, 50/50 image-class balance does not
mean balanced patient cohorts or a 50% clinical disease prevalence.

Canonical patient identifiers use the prefix before case-insensitive `thin` in
the official acquisition keys. The documented two-key acquisition exception is
merged into one canonical patient. The original parasitized/uninfected mapping
files have 151/201 acquisition entries, not 151/201 distinct patients.

The historical audit reports RGB for all 27,558 images, widths of 46–394 pixels,
and heights of 40–385 pixels. It also records two unsupported files and one
unexpected top-level directory entry. These are discovery diagnostics; they are
not additional mapped cell images or proof that the entire raw directory contains
only the approved dataset. No mapped image was excluded from the fixed partitions.

Labels are taken from the dataset classes and authenticated mappings. This
capstone did not independently re-annotate the cells or establish clinical label
accuracy. Patient IDs are used for grouping, never as predictive input features.

## Fixed partition and leakage controls

| Partition | Images | Parasitized | Uninfected | Canonical patients | Infected-patient cohort | Healthy controls |
|---|---:|---:|---:|---:|---:|---:|
| Train | 19,305 | 9,696 | 9,609 | 140 | 105 | 35 |
| Validation | 4,157 | 2,046 | 2,111 | 31 | 23 | 8 |
| Test | 4,096 | 2,037 | 2,059 | 29 | 22 | 7 |
| Total | 27,558 | 13,779 | 13,779 | 200 | 150 | 50 |

The target split is approximately 70/15/15, with seed 42. Connected components
of same-canonical-patient and identical-SHA-256 relationships define
`leakage_group_id`. Entire components stay within one partition; classical
five-fold training cross-validation uses the same grouping principle. Exact
image ratios are secondary to keeping source patients together. The saved audit
reports partition disjointness and no exact-byte duplicates in this version.

Training-only grouped cross-validation selected classical candidates. Validation
served its predeclared diagnostic/CNN-development roles. Final frozen pipelines
were refitted on all 23,462 training-plus-validation images, with zero test images
fitted, then evaluated in the primary 4,096-image final comparison. The separate
replay checked saved predictions. No final-test result authorized reselection.

The original audit's `test_partition_sealed: true` is a historical creation-time
field. Final evaluation is now complete; it must not be read as current sealed
status. [Phase 11 QA](quality/phase11-manual-qa-2026-11-24.md#additional-held-out-image-access)
also discloses user-reported additional manual inference on one held-out image
after evaluation. Immutable audit/evaluation records remain unchanged.

## Representations and limitations

Shared safe decoding applies EXIF orientation and RGB conversion. Classical
models use aspect-preserving black padding and 64 by 64 resizing followed by the
common 1,838-value HOG/LBP/HSV representation. The CNN uses 128 by 128 padding
and resizing with its frozen Torchvision normalization. Training-only augmentation
does not apply to validation, test, or uploaded images.

Patient-disjoint evaluation reduces within-patient leakage but does not prove
generalization across hospitals, staining protocols, devices, populations, or
other parasite species. No independent external dataset evaluation is recorded.
SHA-256 detects byte-identical files, not all visually similar crops. The
[training-only geometry audit](../reports/cnn_geometry_audit.json) and
[foreground audit](../reports/foreground_mask_audit.json) document source-shape
and background signals that can act as shortcuts; grouping does not eliminate
all acquisition-related confounding. The local evidence does not establish
demographic representativeness or subgroup fairness.

The 4,096 test images come from only 29 canonical patients; cells within a
patient are not independent patient-level samples. Native model scores are
uncalibrated. The original evaluation did not compute bootstrap intervals.
Separate [descriptive patient-cluster intervals](../reports/experiments/phase10_patient_bootstrap_2026-12-04.md)
were computed on 2026-12-04 using saved predictions; only 29 patients support
these approximate intervals. This card makes no statistical-significance or
clinical-performance claim.

## Reproducibility and evidence

The saved local audit is `data/interim/dataset_manifest.json`, SHA-256
`63ff40365d648660c670853ffc03fffc94d950888e1632a0ce8c722b9b7e48b8`.
It accompanies the ignored per-image CSV manifest. This preparation checked the
audit's counts and identity agreement with the tracked final-evaluation contract;
it did not independently reread raw images or recompute their checksums.

| Identity | SHA-256/fingerprint |
|---|---|
| Manifest | `88df862ab34bc366f685fcb88410698093e5366077a8fe77eb41108b4a64221f` |
| Fixed split | `ca59c62b189155f766a648818966c8c3691d17c9cbc7b88a21c1a82051947320` |
| Parasitized mapping | `d0367e513397404e980baee2a641bce9ce329a22e62ea9007962dfca2f8418d3` |
| Uninfected mapping | `a8577b21e7154724f4bbd18326218e2c63a99b22ab372b79a7530d36df6dab78` |

Tracked evidence: [dataset/split gate](specifications/post-consultation-roadmap.md#phase-2--establish-dataset-identity-and-leakage-safe-partitions),
[final-evaluation contract](../reports/experiments/phase10_final_evaluation_contract.json),
[completion record](../reports/experiments/phase10_final_evaluation_completion.json),
and [measured final comparison](../reports/experiments/README.md#phase-10-final-evaluation-completion).
The shared roadmap remains the phase authority; this card describes the dataset.
