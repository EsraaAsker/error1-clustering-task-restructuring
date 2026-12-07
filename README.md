# Error-1 Clustering and Task Restructuring

![tests](https://github.com/EsraaAsker/error1-clustering-task-restructuring/actions/workflows/tests.yml/badge.svg)

A negative result, kept because the negative is the finding.

In the KneE-PAD squat data, Error-1 is the class that models lose: in the three-class task its recall falls to about 60% while Correct and Error-2 stay above 93%. This study asks whether that overlap can be resolved by regrouping the task in a reproducible, data-driven way, instead of changing the model or rewriting the labels.

## Protocol

- **Data:** the official raw-derived 2-second segmented feature matrix for squat classes 0, 1 and 2, sensor pair 3+6, 1058 trials (523 Correct, 269 Error-1, 266 Error-2).
- **Folds:** 20 deterministic trial-held-out folds, ExtraTrees with the established settings, window probabilities averaged to one prediction per trial.
- **Clustering:** K-means with k=3, fitted on the training trials of each fold only. Test trials never define clusters, groupings, thresholds or configuration.
- **Groupings:** four task definitions, all fixed before the run. Original labels stay unchanged and no sample is deleted.

## Clustering result

Standardized class-to-cluster centroid distances, mean ± SD over folds:

| Pair | Distance |
|---|---|
| Correct vs Error-1 | 7.35 ± 0.18 |
| Correct vs Error-2 | 7.43 ± 0.09 |
| Error-1 vs Error-2 | 8.92 ± 0.14 |

The dominant-cluster fraction per class is 0.34 for Correct, 0.58 for Error-1 and 0.39 for Error-2: no class owns a cluster, and every cluster mixes labels. Clustering therefore describes the geometry of the representation but cannot justify relabelling.

## Task formulations

| Task | Accuracy | Balanced accuracy | Macro-F1 |
|---|---|---|---|
| original_3class | 85.16 ± 4.08 | 82.50 ± 4.83 | 84.00 ± 4.60 |
| correct_error12 | 85.91 ± 3.41 | 85.90 ± 3.41 | 85.88 ± 3.41 |
| correct1_error2 | 95.74 ± 2.81 | 91.68 ± 5.44 | 93.85 ± 4.27 |
| correct_vs_error2_excluding_error1 | 96.71 ± 3.09 | 95.33 ± 4.13 | 96.19 ± 3.60 |

Collapsing Error-1 into Correct (`correct1_error2`) lifts accuracy to 95.7% but balanced accuracy only to 91.7%, because Error-2 recall drops. Collapsing Error-1 into Wrong (`correct_error12`) buys nothing on any metric. Dropping Error-1 entirely gives the best numbers, and that is exactly the finding: the task is clean once the unobservable class is out of it, and no regrouping rescues Error-1 itself.

## Statistics

Paired Wilcoxon tests over the 20 folds (`wilcoxon_task_formulations.csv`): original three-class against `correct_error12` differs on balanced accuracy (p = 0.0037) but not on accuracy (p = 0.47) or macro-F1 (p = 0.15); against `correct1_error2` the accuracy difference is significant (p = 8.5e-05). The tests compare different task definitions, so a significant difference is a statement about the tasks, not an improvement over the original.

## Files

```
src/run_error1_clustering_restructuring.py      the full experiment
src/ERROR1_CLUSTERING_TASK_RESTRUCTURING_REPORT.md   the written report, with class-wise tables
src/final_error1_clustering_restructuring/      per-fold artifacts:
    task_formulation_summary_mean_sd.csv        the table above
    task_formulation_fold_results.csv           per-fold metrics
    wilcoxon_task_formulations.csv              the paired tests
    original_3class_confusion_matrix.csv        and the other task confusion matrices
    train_only_cluster_contingency.csv          class by cluster, training trials only
    train_only_class_centroid_distances.csv     the distance table
    fold_assignments.csv, manifest.json         the exact protocol
```

## Run

```bash
pip install -r requirements.txt
python src/run_error1_clustering_restructuring.py
```

Set `KNEEPAD_ROOT` to the folder holding the feature matrix, or edit `BASE` at the top of the script. Raw data and the feature matrix are not redistributed here; the derived artifacts above are.

## Tests

```bash
python -m pytest -q
```

Five tests check that the script parses and reads `KNEEPAD_ROOT` without a machine-specific path, that the confusion matrices account for all 1,058 trials, that the four task formulations are present with mean and standard deviation for every metric, that the paired Wilcoxon table has the three comparisons by three metrics with valid p-values, and that the fold assignment covers 20 folds without splitting a trial. CI runs them on every push.
