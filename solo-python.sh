#!/bin/bash
export PATH=/opt/venv/bin:/usr/local/bin:/usr/bin:/bin
export PYTHONPATH=/opt/cv/python:/opt/app
export LD_LIBRARY_PATH=/usr/local/nvidia/lib64:/usr/local/cuda/lib64:/usr/lib/x86_64-linux-gnu
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PP_WAN_WEIGHTS=/workspace/wan-weights
export PP_PREVIEW_ASSETS=/workspace/preview-models
export PP_FP8_SOURCE=official_diffusers_quantize
export PP_FP8_BACKEND=scaled_fp8_linear
export PP_FP8_GRANULARITY=per_row
export PP_VAE_PRECISION=fp32
export PP_RIFE_BATCH_SIZE=4
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
exec /opt/venv/bin/python "$@"
