"""Vision encoder registry, token output and aspect-preserving resize, on tiny random backbones (no downloads)."""

import pytest
import torch

pytest.importorskip("transformers")
from transformers import CLIPVisionConfig, CLIPVisionModel, Dinov2WithRegistersConfig, Dinov2WithRegistersModel

from lerobot.policies.multi_task_dit import vision_encoders as ve
from lerobot.policies.multi_task_dit.configuration_multi_task_dit import MultiTaskDiTConfig
from lerobot.policies.multi_task_dit.modeling_multi_task_dit import ResizeWithPad

TINY = dict(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64, image_size=32,
            patch_size=8)


@pytest.fixture
def tiny_backbones(monkeypatch):
    monkeypatch.setattr(ve.CLIPVisionEncoder, "load", staticmethod(lambda name: CLIPVisionModel(CLIPVisionConfig(**TINY))))
    monkeypatch.setattr(
        ve.HFViTEncoder, "load",
        staticmethod(lambda name: Dinov2WithRegistersModel(Dinov2WithRegistersConfig(**TINY, num_register_tokens=4))))


def test_registry_builds_each_type(tiny_backbones):
    images = torch.rand(3, 3, 32, 32)
    for kind, cls in (("clip", ve.CLIPVisionEncoder), ("hf_vit", ve.HFViTEncoder)):
        enc = ve.make_vision_encoder(kind, "unused").eval()
        assert isinstance(enc, cls)
        cls_feat, tokens = enc(images)
        assert cls_feat.shape == (3, 32, 1, 1) and tokens is None
        assert enc.get_output_shape() == (32, 1, 1)


def test_unknown_type_is_refused():
    with pytest.raises(ValueError, match="vision_encoder_type"):
        ve.make_vision_encoder("resnet", "x")


def test_tokens_are_cls_and_patches_without_registers(tiny_backbones):
    images = torch.rand(2, 3, 32, 32)
    clip, dino = ve.make_vision_encoder("clip", "x").eval(), ve.make_vision_encoder("hf_vit", "x").eval()
    with torch.no_grad():
        _, clip_tokens = clip(images, -1)
        _, dino_tokens = dino(images, -1)
    patches = (32 // 8) ** 2
    assert clip_tokens.shape == (2, 1 + patches, 32)
    assert dino.num_register_tokens == 4
    assert dino_tokens.shape == (2, 1 + patches, 32)


def test_old_configs_stay_clip():
    cfg = MultiTaskDiTConfig()
    assert cfg.vision_encoder_type == "clip" and not cfg.image_resize_pad


def test_clip_type_still_needs_a_clip_name_and_others_do_not():
    with pytest.raises(ValueError, match="CLIP"):
        MultiTaskDiTConfig(vision_encoder_name="facebook/dinov3-vitb16-pretrain-lvd1689m")
    MultiTaskDiTConfig(vision_encoder_type="hf_vit", vision_encoder_name="facebook/dinov3-vitb16-pretrain-lvd1689m")


def test_pixel_stats_follow_the_backbone():
    assert ve.pixel_stats("clip") == ve.CLIP_STATS
    assert ve.pixel_stats("hf_vit") == ve.IMAGENET_STATS


def test_resize_with_pad_keeps_aspect_and_centres():
    x = torch.ones(2, 3, 360, 640)
    out = ResizeWithPad((224, 224))(x)
    assert out.shape == (2, 3, 224, 224)
    rows = out[0, 0].sum(dim=1) > 0
    assert rows.sum().item() == 126  # 360 * 224 / 640
    assert not rows[0] and not rows[-1] and rows[112]
    assert ResizeWithPad((224, 224))(torch.ones(5, 2, 3, 400, 640)).shape == (5, 2, 3, 224, 224)


def test_clip_recipe_is_the_config_default():
    cfg = MultiTaskDiTConfig()
    before = vars(cfg).copy()
    ve.VISION_RECIPES["clip"].apply(cfg)
    assert vars(cfg) == before
    assert not ve.VISION_RECIPES["clip"].pretraining_stats


def test_dinov3_recipe_sets_every_field_together():
    cfg = MultiTaskDiTConfig()
    ve.VISION_RECIPES["dinov3"].apply(cfg)
    assert cfg.vision_encoder_type == "hf_vit" and "dinov3" in cfg.vision_encoder_name
    assert cfg.vision_encoder_lr_multiplier == 1.0
    assert cfg.image_resize_pad and cfg.image_resize_shape == (224, 224) and cfg.image_crop_shape is None
    assert ve.VISION_RECIPES["dinov3"].pretraining_stats


def test_every_recipe_names_a_registered_encoder_and_validates():
    for recipe in ve.VISION_RECIPES.values():
        assert recipe.encoder_type in ve.VISION_ENCODERS
        cfg = MultiTaskDiTConfig()
        recipe.apply(cfg)
        cfg.__post_init__()
