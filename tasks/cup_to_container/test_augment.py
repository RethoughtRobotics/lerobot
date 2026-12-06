"""Tests of augment.py: python -m pytest tasks/cup_to_container/test_augment.py"""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
from augment import ABCAugment, Augmented  # noqa: E402

CAMS = ["observation.images.left", "observation.images.third_eye"]


def item():
    g = torch.Generator().manual_seed(0)
    return {cam: torch.rand(2, 3, 36, 64, generator=g) for cam in CAMS} | {"action": torch.zeros(4)}


def test_shapes_range_and_other_keys_kept():
    aug = ABCAugment(CAMS, geometric=[CAMS[1]], generator=torch.Generator().manual_seed(1))
    before = item()
    after = aug(before)
    for cam in CAMS:
        assert after[cam].shape == before[cam].shape
        assert after[cam].min() >= 0 and after[cam].max() <= 1
        assert not torch.equal(after[cam], before[cam])
    assert torch.equal(after["action"], before["action"])


def test_one_draw_for_all_observation_steps():
    aug = ABCAugment(CAMS, generator=torch.Generator().manual_seed(2))
    frame = torch.rand(1, 3, 36, 64)
    after = aug({cam: frame.repeat(2, 1, 1, 1) for cam in CAMS})
    for cam in CAMS:
        assert torch.allclose(after[cam][0], after[cam][1])


def test_without_geometry_a_flat_grey_image_stays_flat():
    aug = ABCAugment(CAMS, generator=torch.Generator().manual_seed(3))
    after = aug({cam: torch.full((2, 3, 8, 8), 0.5) for cam in CAMS})
    for cam in CAMS:
        assert torch.allclose(after[cam], after[cam].flatten()[0].expand_as(after[cam]))


def test_unknown_geometric_camera_is_refused():
    with pytest.raises(ValueError, match="not in the dataset"):
        ABCAugment(CAMS, geometric=["observation.images.top"])


def test_augmented_dataset_wraps_items():
    data = [item(), item()]
    wrapped = Augmented(data, ABCAugment(CAMS, generator=torch.Generator().manual_seed(4)))
    assert len(wrapped) == 2 and wrapped[1][CAMS[0]].shape == (2, 3, 36, 64)
