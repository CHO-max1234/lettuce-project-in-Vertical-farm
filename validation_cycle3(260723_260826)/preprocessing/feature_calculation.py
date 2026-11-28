"""Expose the validated shared mask and contour features to this cycle's crop adapter."""

import sys

import cv2
import settings as CYCLE

sys.path.insert(0, str(CYCLE.MAIN_PREPROCESS))
from mva_features import FEATURES, FeatureExtractorAndQC

cv2.setNumThreads(1)
