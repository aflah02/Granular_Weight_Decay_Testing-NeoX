#!/usr/bin/env bash
set -euo pipefail
suite=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$suite/../.." && pwd)
dest=$(mktemp -d "$suite/runs/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
git -C "$repo" rev-parse HEAD > "$dest/commit.txt"
image=${GPT_NEOX_IMAGE:-gpt-neox:te}
user="$(id -u):$(id -g)"
if [[ $(docker info --format '{{json .SecurityOptions}}') == *rootless* ]]; then user=0:0; fi
echo "$dest"
exec docker run --rm --user "$user" --network none --shm-size=1g --gpus "\"device=${GPU_DEVICES:-0,1}\"" \
    --volume "$repo:/checkout:ro" --volume "$dest:/results" \
    --env HOME=/tmp --env PYTHONDONTWRITEBYTECODE=1 --env OMP_NUM_THREADS=1 \
    --env NCCL_SOCKET_IFNAME=lo --env GLOO_SOCKET_IFNAME=lo --env NCCL_IB_DISABLE=1 \
    --env NCCL_P2P_DISABLE=1 --env NCCL_SHM_DISABLE=1 --env NCCL_CUMEM_ENABLE=0 \
    --env GIT_CONFIG_COUNT=1 --env GIT_CONFIG_KEY_0=safe.directory --env GIT_CONFIG_VALUE_0=/checkout \
    --env TORCH_NCCL_ASYNC_ERROR_HANDLING=1 --env CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    --entrypoint bash "$image" /checkout/logs/weight_decay_exclude_testing/inside.sh "$@"
