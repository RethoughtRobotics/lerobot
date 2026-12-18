# Rethought LeRobot

Fork of [huggingface/lerobot](https://github.com/huggingface/lerobot) used by [RethoughtAI](https://github.com/RethoughtRobotics/RethoughtAI) for policy training and inference.

## Additions over upstream

- **Multi-Task DiT vision backbones** (`src/lerobot/policies/multi_task_dit/vision_encoders.py`): supports CLIP and Hugging Face ViT backbones (DINOv2, DINOv3) with optional patch cross-attention and aspect-preserving resize/pad.
- **Fast video data loading**: `return_uint8=True` for GPU-side float conversion, single-threaded PyAV fallback (`thread_count=1`), and `tools/reencode_dataset.py` for compact dataset re-encoding.
- **AgileX PiPER robot support** (`src/lerobot/robots/piper/`): see [AGILEX_PIPER.md](AGILEX_PIPER.md).

## Usage

Training and deployment are driven from [RethoughtAI](https://github.com/RethoughtRobotics/RethoughtAI), which pins this fork in its `pyproject.toml`:

```bash
# Re-encode a dataset for faster video decoding
python tools/reencode_dataset.py --src_repo_id <user>/MyTask --dst_repo_id <user>/MyTask_224 --image_size 224 --push --private
```
