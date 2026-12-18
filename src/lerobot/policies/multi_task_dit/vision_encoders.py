"""Vision encoders and presets for Multi-Task DiT."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from lerobot.utils.import_utils import _transformers_available

if TYPE_CHECKING or _transformers_available:
    from transformers import AutoModel, CLIPVisionModel
else:
    AutoModel = None
    CLIPVisionModel = None

CLIP_STATS = ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
IMAGENET_STATS = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


class CLSVisionEncoder(nn.Module):
    """Pretrained vision transformer returning a (B, D, 1, 1) CLS feature and optional spatial tokens."""

    num_non_spatial_tokens = 1
    num_register_tokens = 0
    pixel_stats: tuple[tuple[float, ...], tuple[float, ...]] = IMAGENET_STATS

    def __init__(self, model_name: str):
        super().__init__()
        self.model_name = model_name
        self.model = self.load(model_name)
        self.embed_dim = self.model.config.hidden_size

    @staticmethod
    def load(model_name: str) -> nn.Module:
        raise NotImplementedError

    def forward(self, x: Tensor, token_layer: int | None = None) -> tuple[Tensor, Tensor | None]:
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
    pixel_stats = CLIP_STATS

    @staticmethod
    def load(model_name: str) -> nn.Module:
        return CLIPVisionModel.from_pretrained(model_name)


class HFViTEncoder(CLSVisionEncoder):
    """Hugging Face ViT with a leading CLS token (DINOv2, DINOv3)."""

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
    if encoder_type not in VISION_ENCODERS:
        raise ValueError(f"vision_encoder_type {encoder_type!r}: one of {sorted(VISION_ENCODERS)}")
    return VISION_ENCODERS[encoder_type].pixel_stats


@dataclass(frozen=True)
class VisionRecipe:
    encoder_type: str
    model_name: str
    lr_multiplier: float
    resize_pad: bool
    pretraining_stats: bool

    def apply(self, config) -> None:
        config.vision_encoder_type = self.encoder_type
        config.vision_encoder_name = self.model_name
        config.vision_encoder_lr_multiplier = self.lr_multiplier
        if self.resize_pad:
            config.image_resize_pad = True
            config.image_resize_shape = (224, 224)
            config.image_crop_shape = None


VISION_RECIPES: dict[str, VisionRecipe] = {
    "clip": VisionRecipe("clip", "openai/clip-vit-base-patch16", 0.1, resize_pad=False, pretraining_stats=False),
    "dinov3": VisionRecipe(
        "hf_vit",
        "facebook/dinov3-vitb16-pretrain-lvd1689m",
        1.0,
        resize_pad=True,
        pretraining_stats=True,
    ),
}
