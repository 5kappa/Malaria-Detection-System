# Source package maintenance

Maintenance base: `4d75cd8` (includes merged bootstrap PR #36).
Baseline: 2,093 tests passed with two known SVC warnings; Ruff passed.
Python: existing project `.venv`; `PYTHONPATH=src`. Each pytest run uses a fresh
`--basetemp` beneath ignored `.pytest_cache/` for Git-aware synthetic fixtures.

## Compatibility inventory

Retain old CLI entry points for `environment_report`, `manifest`,
`feature_extraction`, `cnn_stability_runner`, `final_refit_runner`,
`final_evaluation_runner`, `comparison_figures`, `patient_bootstrap`,
`classical_validation`, and `cnn_geometry_audit`. Current documentation or
generated reproduction commands use these names. Forwarders dispatch to `main`
only; internal callers/tests use implementation modules.

Move `folds`, `classical_search`, `classical_selection_benchmark`,
`cnn_feasibility_runner`, and `foreground_mask_audit` commands to their new
subpackage paths without forwarders. Historical audit commands remain tied to
their recorded source revisions. `artifact_publication` stays at the root.

Persistence writers store standard sklearn pipelines, CNN state dictionaries,
and checkpoint tensors/plain records. Histories and identity dataclasses are
converted to dictionaries. No project-symbol persistence alias is indicated by
these formats; synthetic round-trip tests remain required after moves.

Location dependencies: three source scans; both audits' sibling preprocessing
references; figure/bootstrap root discovery; bootstrap's explicit source snapshot
list. Preserve original experiment records, snapshots, configuration, artifacts,
and checksums. No real training, inference, final-test replay, or bootstrap runs
are part of maintenance verification.

## Verification sequence

1. Recursive source identity: test all three scanners for nested edits,
   add/delete/rename, raw line-ending changes, creation order, checkout location,
   and preservation of the flat-tree contract. Keep each scanner's distinct
   additional-input rules.
2. Prepare location-dependent code separately from moves.
3. Move dataset, classical, CNN, reporting, and finalization in separate slices.
   Run focused checks, the full suite, Ruff, and whitespace checks before accepting
   each slice. Retain filenames and update current docs alongside moved modules.

## Completed checks

- Recursive discovery: 24 focused tests and 2,117 full-suite tests passed;
  two known SVC warnings. Ruff and whitespace checks passed. No modules moved.
- Location preparation: 46 focused tests and 2,120 full-suite tests passed;
  two known SVC warnings. Ruff and whitespace checks passed. Package anchoring,
  explicit bootstrap snapshot inputs, snapshot bytes/hashes, and rejection of
  mid-analysis source mutation were checked using synthetic inputs.
- Dataset package: 83 focused tests and 2,121 full-suite tests passed; two known
  SVC warnings. Ruff/whitespace, old manifest CLI and new folds CLI help passed.
  Pre-move synthetic sklearn pipeline bytes and authenticated Torch checkpoint
  bytes loaded unchanged. Bootstrap snapshots now identify dataset implementations.
- Classical package: 132 focused tests and 2,123 full-suite tests passed; two
  known SVC warnings. Four old/new CLI help checks, Ruff/whitespace, and pre-move
  pipeline/checkpoint loading passed. Two additional CLI forwarders are retained;
  no persistence aliases were required.
- CNN package: 65 focused tests and 2,124 full-suite tests passed; two known SVC
  warnings. Three old/new CLI help checks, Ruff/whitespace, checkpoint/resume
  tests, and pre-move persistence loading passed. Only the stability CLI needs
  a forwarder; no saved Python-symbol aliases were added.
- Reporting package: 60 focused tests and 2,129 full-suite tests passed; two known
  SVC warnings. Four CLI help checks, mocked figure-command dispatch,
  package-root/source-snapshot checks, Ruff/whitespace, and pre-move persistence
  loading passed. No real bootstrap analysis or figure regeneration ran.
