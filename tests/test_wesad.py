"""WESAD segmentation and aggregation invariants."""

import numpy as np

from down_stream_tasks.signal_utils import mask_ecg, repeat_last_cycle, splice
from down_stream_tasks.wesad.metrics import interpolate_missing, repair_intervals, summarize


def test_gap_fill_and_repeat():
    wave = np.sin(2 * np.pi * np.arange(500) / 100)[None].astype(np.float32)
    incomplete, gap = mask_ecg(wave, [2], [0], 42)
    assert gap.sum() == 150 and np.all(np.diff(np.flatnonzero(gap)) == 1)
    np.testing.assert_array_equal(incomplete[~gap], wave[~gap])
    np.testing.assert_allclose(repeat_last_cycle(wave, 300), np.tile(wave[:, -100:], (1, 3)))
    np.testing.assert_allclose(interpolate_missing(np.array([1, -1, 3, -1]), np.array([0, 1, 0, 1], bool)),
                               [1, 2, 3, 3])
    assert splice(wave, np.zeros((1, 2, 750))).shape == (1, 2, 1250)


def test_rr_repair_and_gaps():
    cleaned, deltas = repair_intervals([800, 800, 50, 960, 1190, 800])
    np.testing.assert_array_equal(cleaned, [800, 800, 960, 800, 800])
    np.testing.assert_array_equal(deltas, [0, -160, 0])
    _, compact = repair_intervals([800, 800, 50, 960, 1190, 800], compact=True)
    np.testing.assert_array_equal(compact, [0, 160, -160, 0])


def test_block_and_subject_weighting():
    subjects = np.array([0, 1, 1])
    truth = np.zeros((3, 4))
    observed = np.array([[3] * 4, [0] * 4, [0] * 4])
    assert summarize("ecg", observed, truth, subjects)[0]["mae"] == 1.5
    assert summarize("ecg", observed, truth, subjects, by_block=True)[0]["mae"] == 1
