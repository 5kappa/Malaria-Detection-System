# Phase 11 release evidence and archive index

Recorded: 2026-11-24, Asia/Manila. Status: **release candidate, not finalized**.
The pending cards, diagrams, QA follow-up, and plotting module are still being
reviewed on `codex/phase11-capstone-evidence`, based on `9243404`. Final source
commit/tag and an immutable local archive snapshot remain pending.

## Verification index

| Area | Observed evidence | Scope/limit |
|---|---|---|
| Automated implementation checks | Full suite: 2,079 passed, two known SVC warnings; Ruff and whitespace checks passed. | Original development environment; the fresh-environment full suite was not run. |
| Fresh Python environment | Agent checked Python 3.11.15 isolation, all pinned versions, and passing `pip check`. | Same machine; existing local dataset/model assets reused. |
| Interactive/offline dashboard | User reported four-model class/score/details, repeatability, corrupt-upload rejection/recovery, and offline restart passes in existing and fresh environments. | Browser/network observations are user-reported; see [QA coverage](quality/phase11-manual-qa-2026-11-24.md). |
| Dataset accounting | Recomputed manifest/split fingerprints and group disjointness; all 27,558 rows match the current supported-image inventory under the two approved class directories. | Filesystem paths were enumerated; raw image contents were not decoded or rehashed. Unexpected top-level entries remain outside the approved inventory. |
| Saved final artifacts/evidence | Four artifact/metadata pairs, six primary/replay evidence files, four prediction files, and supporting configuration/contract/ledger identities authenticated. | Checksum verification only; no deserialization, training, test inference, or replay. |
| Comparison figures | PNGs visually checked; SVGs parsed and rendered in a local browser without clipping; CSV/provenance/output hashes checked. | Check again when embedding in a particular final document. No confidence intervals or superiority claim. |
| Methodology diagrams | Both Mermaid blocks rendered and visually inspected as PNG/SVG using Mermaid 12.3.0 and Chrome 157.0.8103.79. | Local export configuration is documented below; other hosts may lay out the same source differently. |
| Git exclusions | Dataset, model, final per-image evidence, and generated figure paths are ignored; protected generated directories contain no tracked content except `.gitkeep` placeholders. | The unrelated untracked EDA notebook remains outside this slice. |

The local machine-readable audit is
`reports/experiments/phase11_manual_qa/2026-11-24-release-audit-2.json` (ignored).
It records counts, fingerprints, 41 file checksums, verification limits, the
working-tree baseline, and its script checksum. The earlier `release-audit.json`
is retained; the second audit follows the final preview-provenance refresh.
The local audit script is
`tmp/phase11-release-audit.py`. Neither it nor this index makes the uncommitted
working tree a finalized release.

Partition accounting: train 19,305 images/140 patients; validation 4,157/31;
test 4,096/29; total 27,558 images/200 patients. There are 13,779 images per class
and no excluded manifest rows. Each record's canonical patient, stored SHA-256,
and merged leakage group stays in one partition. The current class-directory
inventory exactly matches authenticated manifest paths; this does not constitute
a new raw-pixel integrity audit.

The saved preflight has two distinct identities. Completion's `preflight_sha256`
authenticates the canonical saved preflight payload before its checksum field
is added. It is not the byte checksum of the enclosing preflight/verification
JSON file. The release audit recomputed that canonical identity using the original
serialization rule and separately recorded the file's byte checksum. Historical
status fields, execution PIDs, source fingerprints, and bytes were retained.

## Archive contents to preserve locally

| Material | Locations and handling |
|---|---|
| Accepted source and documentation | Record final commit/tag after review; include configuration, requirements, source/tests, cards, methodology, QA record, comparison-figure instructions, and this index. |
| Historical experiment configuration and results | Preserve `reports/experiments/` tracked records, especially the final contract, preflight, refit ledger, completion record, and earlier selection/stability reviews. |
| Local final artifact pairs | Preserve `models/final/<model_key>/` bytes and adjacent metadata, using completion's existing artifact/metadata pins. Do not rewrite lifecycle metadata. |
| Local primary/replay evidence | Preserve the reserved `reports/experiments/phase10_final_evaluation/` directory intact, including all four prediction files, primary summary/checksum, membership, and replay records. Never delete reservations to regenerate them. |
| Dataset identity and grouping | Preserve the local manifest CSV/JSON, official mapping CSVs, and training-fold CSV/JSON; retain their fingerprints. Raw images remain in their original local location; record backup location separately when archival is finalized. |
| Environment evidence | Preserve `reports/environment.json`, applicable local environment reports, and `tmp/clean-environment/installed-packages.txt`; preserve recorded requirement/snapshot hashes from the QA record. Do not copy entire virtual environments as a substitute for requirements. |
| Comparison exports | Preserve all PNG/SVG files, `plotted_values.csv`, and `provenance.json` in `reports/figures/phase11_final_comparison/`. |
| Methodology exports and preview tooling | Preserve `reports/figures/phase11_methodology/`, its `preview-provenance.json`, and local `tmp/diagram-preview/render.cjs`, `package.json`, and `package-lock.json`. The Mermaid source remains tracked in `docs/methodology.md`. |
| QA details | Preserve ignored `reports/experiments/phase11_manual_qa/` notes, including the disclosed additional held-out-image access. Keep per-image identifiers local. |

## Finalization still required

1. Review the pending source/documentation and accept the capstone evidence.
2. Commit and integrate the release slice separately from earlier Phase 10 review
   branches; record the exact accepted release commit/tag.
3. Create the local archive from that accepted source state, copying the original
   evidence bytes and derived exports without regenerating primary evaluation.
4. Verify the archive members against their source checksums, record the archive's
   checksum and backup location, and then close the archival gate.

No local archive has been created by this audit, and Phase 11 is not declared
complete. Any later source change must be assessed for its affected checks.
Broad source-folder refactoring remains post-release work; optional bootstrap
remains deferred and must use only saved predictions if later authorized.

The evaluator closeout is merged through PR #31. Its GitHub reviews endpoint
returned no submitted reviews when checked on 2026-11-24; any assessment performed
outside that endpoint still needs confirmation. Merge status is not substituted
for a documented reviewer assessment.
