# Phase 11 release evidence and archive index

Updated: 2026-11-25, Asia/Manila. **Required technical gate met; local archive and
secondary copy verified.** The accepted source is merged PR #34 at
`6ad08f93df44d8c18e44382f80a727045d1ba230`. The
[archive/closeout receipt](quality/phase11-release-archive-2026-11-25.md) records
exact paths, checksums, restore scope, reviewer receipts, and verification limits.
Closeout documentation is prepared for review on `docs/phase11-release-archive`.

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
`tmp/phase11-release-audit.py`. That audit predates acceptance and is retained
unchanged; the later closeout receipt establishes archive finalization against
the accepted commit rather than treating the earlier working-tree audit as a release.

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

## Archive contents preserved locally

| Material | Locations and handling |
|---|---|
| Accepted source and documentation | Commit `6ad08f9` is preserved as canonical source/history and an execution-byte snapshot, including configuration, requirements, source/tests, cards, methodology, QA record, comparison-figure instructions, and this index as it existed at that commit. The newer closeout receipt is a separate record. |
| Historical experiment configuration and results | Preserve `reports/experiments/` tracked records, especially the final contract, preflight, refit ledger, completion record, and earlier selection/stability reviews. |
| Local final artifact pairs | Preserve `models/final/<model_key>/` bytes and adjacent metadata, using completion's existing artifact/metadata pins. Do not rewrite lifecycle metadata. |
| Local primary/replay evidence | Preserve the reserved `reports/experiments/phase10_final_evaluation/` directory intact, including all four prediction files, primary summary/checksum, membership, and replay records. Never delete reservations to regenerate them. |
| Dataset identity and grouping | Local manifest CSV/JSON, official mapping CSVs, and training-fold CSV/JSON are included with their fingerprints. Raw images remain in their original local location; this archive does not establish a separate raw-image backup. |
| Environment evidence | Preserve `reports/environment.json`, applicable local environment reports, and `tmp/clean-environment/installed-packages.txt`; preserve recorded requirement/snapshot hashes from the QA record. Do not copy entire virtual environments as a substitute for requirements. |
| Comparison exports | Preserve all PNG/SVG files, `plotted_values.csv`, and `provenance.json` in `reports/figures/phase11_final_comparison/`. |
| Methodology exports and preview tooling | Preserve `reports/figures/phase11_methodology/`, its `preview-provenance.json`, and local `tmp/diagram-preview/render.cjs`, `package.json`, and `package-lock.json`. The Mermaid source remains tracked in `docs/methodology.md`. |
| QA details | Preserve ignored `reports/experiments/phase11_manual_qa/` notes, including the disclosed additional held-out-image access. Keep per-image identifiers local. |

## Finalization record

1. Capstone evidence was reviewed and integrated through PR #34; the evaluator
   closeout review is confirmed through PR #31 conversation receipts.
2. Source is pinned to the full accepted merge commit, not a moving branch name.
3. A local archive copied source, original evidence bytes, and derived exports
   without regenerating primary evaluation.
4. All 179 ZIP members were verified, the source Git bundle restored to the
   accepted commit, and the user-selected second local copy matched. Exact
   checksums and locations are in the closeout receipt.

The archive and required technical checks are complete. The remaining workflow
is review/commit of this closeout documentation. Any later source change must
be assessed for its affected checks.
Broad source-folder refactoring remains post-release work; optional bootstrap
remains deferred and must use only saved predictions if later authorized.

The formal review arrays were empty, but both PR conversations contain completed
Codex code-review summaries and receipts with no findings. Those receipts and
the user's confirmation were collected on 2026-11-25 and preserved alongside
both archive copies. This is code-review evidence, not a claim of human/security
review. See the closeout receipt for direct source links.
