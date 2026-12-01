"""Vision encoders for Multi-Task DiT, chosen by `config.vision_encoder_type`.

Each encoder maps a batch of RGB images (B, 3, H, W) to one global feature (B, D, 1, 1) and reports that shape
through `get_output_shape`; the observation encoder concatenates these per camera. A new backbone is a class
with that interface added to VISION_ENCODERS, selected by its key, so checkpoints of the existing types keep
loading unchanged.

- "clip": CLIP's vision tower (CLIPVisionModel), its CLS token. The original encoder.
- "hf_vit": any Hugging Face ViT that AutoModel loads and whose `last_hidden_state[:, 0]` is the CLS token
  after the final norm: DINOv2 and DINOv3 (whose register tokens follow the CLS token), SigLIP excluded (it
  has no CLS token). DINOv3 ViT-B/16 is the vision backbone of ABC-DiT (Amazon FAR, "Scalable Behavior
  Cloning with Open Data, Training, and Evaluation", 2026), which trains it at the policy's learning rate.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from lerobot.utils.import_utils import _transformers_available

if TYPE_CHECKING or _transformers_available:
    from transformers import AutoModel, CLIPVisionModel
else:
    AutoModel = None
    CLIPVisionModel = None


# Per-channel RGB mean and std each backbone was pretrained with, for image_stats "encoder"
# (ABC-DiT normalizes this way, abc_minimal/preprocess.py NORM_PRESETS).
CLIP_STATS = ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
IMAGENET_STATS = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


class CLSVisionEncoder(nn.Module):
    """A pretrained vision transformer reduced to its CLS token, as (B, D, 1, 1)."""

    num_non_spatial_tokens = 1
    pixel_stats: tuple[tuple[float, ...], tuple[float, ...]] = IMAGENET_STATS

    def __init__(self, model_name: str):
        super().__init__()
        self.model_name = model_name
        self.model = self.load(model_name)
        self.embed_dim = self.model.config.hidden_size

    @staticmethod
    def load(model_name: str) -> nn.Module:
        raise NotImplementedError

    # Tokens between the CLS token and the patches that carry no image location (DINOv3's registers).
    num_register_tokens = 0

    def forward(self, x: Tensor, token_layer: int | None = None) -> tuple[Tensor, Tensor | None]:
        """The CLS feature (b, d, 1, 1) and, with `token_layer`, that hidden layer's CLS and patch tokens
        (b, t, d), for vision_cross_attention."""
        outputs = self.model(pixel_values=x, output_hidden_states=token_layer is not None)
        cls_token = outputs.last_hidden_state[:, 0]
        tokens = None
        if token_layer is not None:
            hidden = outputs.hidden_states[token_layer]
            tokens = torch.cat([hidden[:, :1], hidden[:, 1 + self.num_register_tokens :]], dim=1)
        return cls_token.reshape(cls_token.shape[0], self.embed_dim, 1, 1), tokens

    def get_output_shape(self) -> tuple:
        return (self.embed_dim, 1, 1)


class CLIPVisionEncoder(CLSVisionEncoder):
    """CLIP's vision tower."""

    pixel_stats = CLIP_STATS

    @staticmethod
    def load(model_name: str) -> nn.Module:
        return CLIPVisionModel.from_pretrained(model_name)


class HFViTEncoder(CLSVisionEncoder):
    """Any Hugging Face ViT with a leading CLS token (DINOv2, DINOv3: both pretrained on ImageNet statistics)."""

    def __init__(self, model_name: str):
        super().__init__(model_name)
        self.num_register_tokens = getattr(self.model.config, "num_register_tokens", 0)

    @staticmethod
    def load(model_name: str) -> nn.Module:
        return AutoModel.from_pretrained(model_name)


VISION_ENCODERS: dict[str, type[CLSVisionEncoder]] = {
    "clip": CLIPVisionEncoder,
    "hf_vit": HFViTEncoder,
}


def make_vision_encoder(encoder_type: str, model_name: str) -> CLSVisionEncoder:
    if encoder_type not in VISION_ENCODERS:
        raise ValueError(f"vision_encoder_type {encoder_type!r}: one of {sorted(VISION_ENCODERS)}")
    return VISION_ENCODERS[encoder_type](model_name)


def pixel_stats(encoder_type: str) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """(mean, std) per RGB channel that `encoder_type`'s backbone was pretrained with."""
    if encoder_type not in VISION_ENCODERS:
        raise ValueError(f"vision_encoder_type {encoder_type!r}: one of {sorted(VISION_ENCODERS)}")
    return VISION_ENCODERS[encoder_type].pixel_stats
