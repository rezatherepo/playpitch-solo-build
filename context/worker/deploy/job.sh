#!/bin/bash
set -euo pipefail
umask 077
cd /opt/app
state=/run/solo
exec 8>"$state/lock"
flock -n 8
[[ ! -e "$state/spent" ]] || { echo 'Attempt already consumed' >&2; exit 73; }
case "$1" in
  check)
    export CUDA_VISIBLE_DEVICES=-1
    python -c 'import cv2, worker.fast_preview.solo, worker.fast_preview.handler; assert hasattr(cv2,"FaceRecognizerSF")'
    if [[ ! -s "$state/verified.json" ]]; then
      timeout --kill-after=10s 850s python -m worker.fast_preview.verify_assets \
        --weights "$PP_WAN_WEIGHTS" --assets "$PP_PREVIEW_ASSETS" \
        --components core_config text_encoder tokenizer vae transformer transformer_2 lightx2v_v1 \
        > "$state/pending.json"
      python -c 'import json; assert json.load(open("/run/solo/pending.json"))["ok"] is True'
      mv "$state/pending.json" "$state/verified.json"
    fi
    printf 'SOLO_ASSETS_VERIFIED sha256:%s\n' "$(sha256sum "$state/verified.json" | cut -d' ' -f1)"
    ;;
  render)
    test -s "$state/verified.json"
    mkdir "$state/spent"
    # A fresh engine verifies all mutable files again. Never auto-retry a job on disconnect.
    export PP_SOLO_OWNER_TRIAL=1 CUDA_VISIBLE_DEVICES=0
    exec timeout --kill-after=20s 680s python -u -m worker.fast_preview.solo
    ;;
  *) exit 64 ;;
esac
