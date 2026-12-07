"""Guards the published negative result and its statistics."""

import ast
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "src" / "final_error1_clustering_restructuring"
TASKS = {"original_3class", "correct_error12", "correct1_error2", "correct_vs_error2_excluding_error1"}


def test_script_parses_and_reads_the_root_from_the_environment():
    path = ROOT / "src" / "run_error1_clustering_restructuring.py"
    text = path.read_text()
    ast.parse(text, filename=str(path))
    assert "KNEEPAD_ROOT" in text
    assert "/home/" not in text, "the script must not hardcode a home directory"


def test_original_confusion_matrix_accounts_for_every_trial():
    matrix = pd.read_csv(ART / "original_3class_confusion_matrix.csv", index_col=0)
    assert list(matrix.index) == ["Correct", "Error-1", "Error-2"]
    assert int(matrix.to_numpy().sum()) == 1058, "the protocol states 1,058 trials"


def test_four_task_formulations_are_reported():
    df = pd.read_csv(ART / "task_formulation_summary_mean_sd.csv", header=[0, 1], index_col=0)
    assert set(df.index) == TASKS
    for metric in ("accuracy", "balanced_accuracy", "macro_f1"):
        assert (metric, "mean") in df.columns
        assert df[(metric, "mean")].between(0, 1).all()


def test_wilcoxon_table_has_three_comparisons_by_three_metrics():
    df = pd.read_csv(ART / "wilcoxon_task_formulations.csv")
    assert set(df.columns) == {"comparison", "metric", "W", "p_value"}
    assert len(df) == 9
    assert df["p_value"].between(0, 1).all()
    assert (df["W"] >= 0).all()


def test_folds_never_split_a_trial():
    folds = pd.read_csv(ART / "fold_assignments.csv")
    assert folds["fold"].nunique() == 20
    assert set(folds["split"]) == {"train", "test"}
    test_rows = folds[folds["split"] == "test"]
    assert test_rows["trial_id"].is_unique, "a trial is held out in exactly one fold"
    assert len(test_rows) == 1058
