"""Patient separation and AF feature tests."""

import numpy as np
import pytest

from down_stream_tasks.mimic_perform_af.evaluate import fold_metrics
from down_stream_tasks.mimic_perform_af.fit import interval_features, probabilities
from down_stream_tasks.mimic_perform_af.prepare import make_folds, validate_folds


def test_subject_folds():
    labels = {i: int(i < 18) for i in range(33)}
    folds = make_folds(labels, seed=42)
    assert validate_folds(folds, labels) == list(range(33))
    assert len(set.intersection(*(set(f["train"]) for f in folds))) == 7
    assert sum(len(f["test"]) for f in folds) == 26
    folds[0]["test"].append(folds[0]["train"][0])
    with pytest.raises(ValueError):
        validate_folds(folds, labels)


def test_rr_features_and_fold_specific_predictions():
    assert interval_features([]) == (0, 0, 0, 0, 0, 0)
    np.testing.assert_allclose(interval_features([0, 125, 375]), [3, 1.5, 0.5, 1, 1 / 3, 1])
    weights = np.zeros((2, 19))
    weights[:, 6:12] = 1
    weights[1, -1] = np.log(3)
    np.testing.assert_allclose(probabilities(np.zeros((2, 6)), np.array([1, 0]), weights), [0.75, 0.5])
    rows = fold_metrics("x", np.array([1, 0]), np.array([0.5, 0.2]), np.array([0, 0]))
    assert rows[0]["accuracy"] == rows[0]["auroc"] == 1.0


def test_paper_partitions():
    import json
    from pathlib import Path

    filename = Path(__file__).resolve().parents[1] / "configs/downstream/af_folds.json"
    folds = json.loads(filename.read_text())
    labels = {i: int(i < 19) for i in range(35)}
    assert len(validate_folds(folds, labels)) == 33
    test = [i for fold in folds for i in fold["test"]]
    assert len(set(test)) == 26 and sum(labels[i] for i in test) == 15
    assert len(set.intersection(*(set(fold["train"]) for fold in folds))) == 7
