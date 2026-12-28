#!/usr/bin/env bash
# From the extracted bundle on an owner-controlled Linux CPU Docker builder.
set -euo pipefail
cd "$(dirname "$0")"
(cd context && sha256sum --quiet -c ../context.sha256)
base='runpod/pytorch@sha256:4d1721e62b56d345c83b4fd6090664be6daf9312caab5b2e76f23d8231941851'
docker buildx build --platform linux/amd64 --target solo_pod --load \
  --build-arg "BASE_IMAGE=$base" --iidfile solo-pod.id -t playpitch-solo:private \
  -f context/worker/Dockerfile.fast-preview context
id="$(cat solo-pod.id)"
[[ "$id" =~ ^sha256:[0-9a-f]{64}$ ]]
test "$(docker image inspect --format '{{.Id}}' playpitch-solo:private)" = "$id"
mkdir -p checks
run=(docker run --rm --network none --pull=never -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES=-1)
"${run[@]}" --entrypoint python "$id" -m pip check
"${run[@]}" --entrypoint python "$id" -m pip inspect > checks/python.json
"${run[@]}" --entrypoint dpkg-query "$id" -W > checks/os.tsv
"${run[@]}" --entrypoint python "$id" -c 'import cv2, worker.fast_preview.solo, worker.fast_preview.handler; assert hasattr(cv2, "FaceRecognizerSF")'
timeout --kill-after=10s 120s docker run --rm --network none --pull=never -i \
  -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES=-1 --entrypoint /bin/bash "$id" -s < pod-smoke.sh
echo 'CPU image checks passed. No registry push or Pod creation performed.'
