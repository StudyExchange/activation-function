#!/usr/bin/env bash
# Run a command inside a GPU-enabled container with the project mounted.
# Usage: scripts/gpu_run.sh <python-script-and-args...>
set -euo pipefail
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec docker run --rm \
  --device /dev/nvidia0 --device /dev/nvidiactl \
  --device /dev/nvidia-uvm --device /dev/nvidia-uvm-tools \
  --ipc=host --shm-size=16g --memory=40g --cpus=8 \
  -v /usr/lib/x86_64-linux-gnu:/hostlibs:ro \
  -v /opt/WorkBuddy/resources/runtime/python:/opt/WorkBuddy/resources/runtime/python:ro \
  -v /home/andy/.workbuddy/binaries/python:/home/andy/.workbuddy/binaries/python:ro \
  -v "$PROJ":"$PROJ" \
  -e LD_LIBRARY_PATH=/hostlibs -e PYTHONUNBUFFERED=1 \
  -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4 -e MKL_NUM_THREADS=4 \
  -w "$PROJ/src" \
  ubuntu:24.04 \
  /home/andy/.workbuddy/binaries/python/envs/ml/bin/python "$@"
