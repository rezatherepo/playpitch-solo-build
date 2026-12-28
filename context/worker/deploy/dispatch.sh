#!/bin/bash
# Accept precisely the two commands issued by the local Solo provider.
set -euo pipefail
case "$(printenv SSH_ORIGINAL_COMMAND)" in
  'bash ~/playpitch-solo/remote.sh check') mode=check ;;
  'bash ~/playpitch-solo/remote.sh render') mode=render ;;
  *) exit 64 ;;
esac
exec /usr/bin/env -i HOME=/home/solo LANG=C.UTF-8 \
  PATH=/opt/venv/bin:/usr/local/bin:/usr/bin:/bin PYTHONPATH=/opt/cv/python:/opt/app \
  LD_LIBRARY_PATH=/usr/local/nvidia/lib64:/usr/local/cuda/lib64:/usr/lib/x86_64-linux-gnu \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 \
  PP_WAN_WEIGHTS=/workspace/wan-weights PP_PREVIEW_ASSETS=/workspace/preview-models \
  PP_FP8_SOURCE=official_diffusers_quantize PP_FP8_BACKEND=scaled_fp8_linear PP_FP8_GRANULARITY=per_row \
  PP_DEVICE=cuda PP_VAE_PRECISION=fp32 PP_RIFE_BATCH_SIZE=4 /opt/solo/job.sh "$mode"
