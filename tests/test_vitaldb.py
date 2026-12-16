"""PulseDB-VitalDB sampling and pressure endpoint tests."""

import numpy as np

from down_stream_tasks.vitaldb_bp.metrics import aggregate, direction, patient_weights, read_bp, summarize
from down_stream_tasks.vitaldb_bp.prepare import beat_flags, pick_balanced, screen_file


def test_quota_and_beats():
    patients = np.repeat([0, 1, 2], [1, 8, 9])
    selected = pick_balanced(patients, 7, 42)
    np.testing.assert_array_equal(np.bincount(patients[selected]), [1, 3, 3])
    assert not any(beat_flags(5, 5, 5, 2, 3).values())
    assert beat_flags(5, 5, 5, 3, 2)["too_few_beats"]


def test_pressure_endpoints():
    # Place troughs at integer samples so each beat spans exactly 125 points.
    x = 95 + 20 * np.cos(2 * np.pi * (np.arange(750) + 0.5) / 125)
    levels, count, linear = read_bp(x[None, :500], trend=True)
    assert count[0] == 3
    np.testing.assert_allclose(linear, levels, atol=0.1)
    means, low = aggregate(np.array([[x, x - 40]]))
    np.testing.assert_allclose(means[0, 2], 75)
    np.testing.assert_allclose(low, [0.5])
    np.testing.assert_array_equal(direction(np.array([-5, 0, 5])), [-1, 0, 1])


def test_patient_weights_and_thresholds():
    patients = np.array([0, 0, 1])
    np.testing.assert_allclose(patient_weights(patients), [0.5, 0.5, 1.0])
    before = np.array([[100, 60, 80], [90, 50, 60], [100, 40, 65]])
    truth = np.array([[110, 70, 85], [90, 50, 60], [90, 30, 55]])
    rows = summarize(patients, before, truth, {"extra": truth}, np.array([0, 1, 1]), np.ones(3, bool))
    assert rows[3]["value"] == rows[4]["value"] == rows[5]["value"] == 1
    assert rows[5]["windows"] == 2


def test_single_segment_mat_file(tmp_path):
    import h5py

    path = tmp_path / "subject.mat"
    wave = np.sin(2 * np.pi * np.arange(1250) / 125)
    with h5py.File(path, "w") as f:
        wins = f.create_group("Subj_Wins")
        wins["ABP_Raw"] = 100 + 20 * wave
        wins["ECG_Record"] = wins["PPG_Record"] = wave
        wins["SegSBP"], wins["SegDBP"] = [120], [80]
        wins["SubjectID"] = [65]
        for key in ("ABP_SPeaks", "PPG_SPeaks", "ECG_RPeaks"):
            wins[key] = np.arange(31, 1250, 125)
    assert screen_file(path) == [("A", 0)]
