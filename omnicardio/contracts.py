# Author: Zheyu Wang
"""Channel order and arterial pressure normalization."""

from enum import IntEnum

BP_MEAN = 100.0
BP_SCALE = 50.0

LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
SIGNAL_LENGTH = 1250
STORAGE_SCALE = 32767


class Modality(IntEnum):
    PPG = 0
    BP = 1
    ECG = 2

    def getlen(self):
        return 3


def normalize_bp(x):
    return (x - BP_MEAN) / BP_SCALE


def denormalize_bp(x):
    return x * BP_SCALE + BP_MEAN
