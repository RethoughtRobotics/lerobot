"""Training-time image augmentation, as ABC-DiT does it (Allshire et al. 2026, abc_minimal/preprocess.py
augment_and_normalize), applied to dataset items before the policy's normalization.

Every camera: brightness x U(0.7, 1.3), contrast about the image mean x U(0.6, 1.4), saturation about the
grey value x U(0.5, 1.5), clamped to [0, 1]. Cameras in `geometric` (ABC: its fixed scene camera) are also
rotated by U(-5, 5) degrees and cropped to a random 95% window resized back. One draw per camera per item is
shared across its observation steps, so the frames of one sample stay consistent with each other.
"""

from __future__ import annotations

import torch
import torchvision.transforms.v2.functional as TF


class ABCAugment:
    def __init__(self, cameras: list[str], geometric: list[str] = (), brightness=(0.7, 1.3), contrast=(0.6, 1.4),
                 saturation=(0.5, 1.5), rotate_deg: float = 5.0, crop_frac: float = 0.95, generator=None):
        unknown = set(geometric) - set(cameras)
        if unknown:
            raise ValueError(f"geometric augmentation for cameras not in the dataset: {sorted(unknown)}")
        self.cameras, self.geometric = list(cameras), set(geometric)
        self.brightness, self.contrast, self.saturation = brightness, contrast, saturation
        self.rotate_deg, self.crop_frac = rotate_deg, crop_frac
        self.generator = generator

    def _u(self, lo: float, hi: float) -> float:
        return lo + (hi - lo) * torch.rand(1, generator=self.generator).item()

    def colour(self, x: torch.Tensor) -> torch.Tensor:
        """x: (..., 3, h, w) in [0, 1]; one draw for all of it."""
        x = x * self._u(*self.brightness)
        mean = x.mean(dim=(-3, -2, -1), keepdim=True)
        x = (x - mean) * self._u(*self.contrast) + mean
        grey = x.mean(dim=-3, keepdim=True)
        x = grey + (x - grey) * self._u(*self.saturation)
        return x.clamp(0, 1)

    def geometry(self, x: torch.Tensor) -> torch.Tensor:
        """x: (..., 3, h, w); rotate, then a random crop_frac window resized back to (h, w)."""
        h, w = x.shape[-2:]
        x = TF.rotate(x, self._u(-self.rotate_deg, self.rotate_deg), interpolation=TF.InterpolationMode.BILINEAR)
        ch, cw = int(h * self.crop_frac), int(w * self.crop_frac)
        top = int(torch.randint(0, h - ch + 1, (1,), generator=self.generator))
        left = int(torch.randint(0, w - cw + 1, (1,), generator=self.generator))
        return TF.resized_crop(x, top, left, ch, cw, [h, w], antialias=True)

    def __call__(self, item: dict) -> dict:
        item = dict(item)
        for cam in self.cameras:
            x = item[cam]
            if cam in self.geometric:
                x = self.geometry(x)
            item[cam] = self.colour(x)
        return item


class Augmented(torch.utils.data.Dataset):
    """`dataset` with `augment` applied to every item it returns (training sets only)."""

    def __init__(self, dataset, augment):
        self.dataset, self.augment = dataset, augment

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, i):
        return self.augment(self.dataset[i])

    def __getattr__(self, name):
        if name == "dataset":  # not set yet while unpickling in a worker
            raise AttributeError(name)
        return getattr(self.dataset, name)
