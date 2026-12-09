"""Tests of train.py's correction-frame selection: python -m pytest tasks/cup_to_container/test_corrections_sampling.py"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from train import frames_before_interventions, intervention_mask  # noqa: E402


def test_intervention_mask_keeps_only_driven_frames():
    assert intervention_mask([0, 1, 1, 0, 1]).tolist() == [False, True, True, False, True]


def test_intervention_mask_reads_column_shapes_and_floats():
    assert intervention_mask(np.array([[0.0], [1.0], [0.4], [0.6]])).tolist() == [False, True, False, True]


def test_intervention_mask_is_disjoint_from_the_skipped_policy_frames():
    intervention = [0, 0, 0, 1, 1, 0, 0]
    skip = frames_before_interventions(intervention, [0] * 7, 2)
    assert not (skip & intervention_mask(intervention)).any()
