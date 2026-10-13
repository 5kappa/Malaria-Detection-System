# Pre-consultation project baseline

The complete shared repository state from before the adviser-approved modeling
migration is preserved by the immutable commit:

```text
72f4d56
```

Commit `72f4d56` is the last committed five-classifier baseline. It includes the
working environment-report command, configuration contracts, recursive dataset
discovery, image validation, and their tests.

The legacy design used Logistic Regression, Decision Tree, k-Nearest
Neighbors, Gaussian Naive Bayes, and Random Forest. It is retained for history
and comparison, but it is not an active project specification.

Use Git to inspect an old file without replacing the working tree:

```powershell
git show 72f4d56:configs/pipeline.json
```

To inspect the complete legacy repository safely, create a separate worktree
from the commit rather than copying legacy Python modules into the active source
or test directories:

```powershell
git worktree add ../malaria-pre-consultation 72f4d56
```

The active migration replaces only conflicting contracts and preserves
compatible implementation work. Private files under `learning/` are excluded
from the shared repository and are not part of this legacy checkpoint.
