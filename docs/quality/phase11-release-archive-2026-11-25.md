# Phase 11 release archive and closeout

Recorded: 2026-11-25, Asia/Manila. **Required Phase 11 technical gate met.**
This closeout documentation is prepared locally for its own commit/review; the
accepted source archived below is the already merged capstone-evidence state.

## Accepted source and review

- Accepted release commit: `6ad08f93df44d8c18e44382f80a727045d1ba230`, merge of
  [PR #34](https://github.com/5kappa/Malaria-Detection-System/pull/34).
- Capstone implementation commit: `5e050856fea3c175f3fa46cf5029133a729b1191`.
- Evaluator closeout review: Codex review completed for
  `c856a15fdb6622f150ee4e7025e808a0ddfe6ef6` with no findings in the
  [PR #31 summary](https://github.com/5kappa/Malaria-Detection-System/pull/31#issuecomment-7107251968)
  and [receipt](https://github.com/5kappa/Malaria-Detection-System/pull/31#issuecomment-7107291356).
- Capstone review: Codex review completed for `5e05085` with no findings in the
  [PR #34 summary](https://github.com/5kappa/Malaria-Detection-System/pull/34#issuecomment-7134840884)
  and [receipt](https://github.com/5kappa/Malaria-Detection-System/pull/34#issuecomment-7134876540).

The user confirmed both PRs were reviewed before merge. The formal GitHub review
arrays were empty because these Codex results were conversation comments. This
records automated code-review evidence, not an independent human/security audit.
Raw review receipts are preserved alongside both archive copies, SHA-256
`03621fc15f28fdd68ca01dc9f91ff645707b6ab6675bd1e15ec5e5797992e5f9`.

## Verified local archive

Archive filename: `malaria-phase11-6ad08f9-2026-11-25-v2.zip`.

| Property | Verified result |
|---|---|
| Size | 402,385,548 bytes |
| ZIP members verified | 179 |
| ZIP SHA-256 | `775765abdb4962be5c14fcd6a8dabf02ec0460edecffd9a3600a5d8e21ca72ea` |
| Archive manifest SHA-256 | `a25092e35d4417f76148e4f0f5279d2f5052aba8a55dde7505d05f5a0791549e` |
| Every member checked after writing | SHA-256 matched its source/literal input |
| Git history restore check | Bundle cloned into a separate bare repository; `main` resolves to the accepted full commit |
| Secondary copy | All copied files matched the primary copy; ZIP hash independently rechecked |

Primary directory:
`D:\Coding\ML\Malaria Detection System\reports\archives\malaria-phase11-6ad08f9-2026-11-25-v2`

Secondary directory, explicitly selected by the user:
`D:\Coding\ML\Backup\malaria-phase11-6ad08f9-2026-11-25-v2`

Both locations are on drive D. This is a verified second local copy, not evidence
of an independent-device/off-site backup. Neither copy was uploaded to Git.

Each directory contains the ZIP, `ARCHIVE-MANIFEST.json`, `SHA256SUMS.txt`,
`RESTORE.md`, primary verification, and separate backup verification. The primary
verification retains `pending_separate_verification` for the secondary copy;
`backup-verification.json` establishes subsequent success without rewriting the
earlier record. Review receipts were collected afterward and added to both
directories with their own checksum/verification, leaving the ZIP unchanged.

An earlier build attempt stopped at the canonical-source byte guard because
Git's default archive export applied CRLF conversion. It produced no completed
release ZIP or backup. Its separate started/scratch directories were retained;
use the verified `v2` directories above.

## Scope and restore boundary

The ZIP preserves canonical accepted Git source, reachable Git history, and an
exact runtime/evidence overlay. The canonical source ZIP was exported with
`core.autocrlf=false` and `core.eol=lf`; the runtime snapshot retains original
working-copy bytes. This distinction preserves both Git-object identities and
checksum-bound execution files such as `configs/pipeline.json`. Figure-source
checksums match the canonical Git blobs. No expected checksum was rewritten to
accept different evidence.

Included local assets: the four final model/metadata pairs; reviewed CNN
stability checkpoints; original primary/replay/prediction evidence; dataset
manifest and training-fold records; official mapping CSVs; feature metadata;
environment reports/full installed-package snapshots; comparison and methodology
exports/provenance; local QA/audit notes; and archive/preview tooling.

Excluded: raw cell images, feature-matrix caches, virtual environments,
`node_modules`, and the unrelated untracked EDA notebook. Raw images remain at
`D:\Coding\ML\Malaria Detection System\data\raw\cell_images`; a separate raw-image
backup was not established by this operation. Restore them separately against
the stored dataset identity when reproducing workflows that require them.

The package is not a vendored offline dependency installer. Recreate Python 3.11
from the pinned requirements, follow the included `RESTORE.md`, and retain the
original lifecycle fields, checksums, source fingerprints, and execution PIDs.
Full restored-dashboard inference was not run; validation comprised member/ZIP
hashes, a Git bundle restore check, and byte-for-byte secondary-copy checks.

## Gate evidence and remaining boundaries

Dataset/model cards, methodology diagrams, comparison tables/figures,
limitations, and leakage-prevention explanation are integrated through PR #34.
The original development environment passed 2,079 tests with two known SVC
warnings, plus Ruff/whitespace checks. Fresh Python 3.11.15 isolation, pinned
versions, and `pip check` were directly verified; four-model offline dashboard
behavior in original and fresh environments is user-reported.

Release accounting matched all 27,558 approved-class image paths to the manifest,
recomputed manifest/split identities and group disjointness, and authenticated
41 preserved files without decoding/rehashing raw images. See
[release evidence](../release-evidence.md) and
[manual QA limits](phase11-manual-qa-2026-11-24.md).

No fitting, tuning, model replacement, final-test inference, or replay ran during
archive creation. Historical Phase 10 evidence was copied unchanged. Additional
earlier user-reported held-out-image access remains disclosed in the QA record.
This archival/documentation slice did not rerun the automated suite.

Optional patient-cluster bootstrap remains deferred until separately requested;
it must use saved predictions. Source-folder refactoring is post-release work.
Neither deferred task is necessary to satisfy this required Phase 11 gate.
