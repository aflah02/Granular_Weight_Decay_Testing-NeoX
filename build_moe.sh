#!/usr/bin/env bash
set -eu
cd "$(mktemp -d)"
export MAX_JOBS=${MAX_JOBS:-3} TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-9.0}
python -m pip install --no-deps --no-build-isolation --target /suite/moe_packages grouped-gemm==0.1.6 stanford-stk==0.7.1
python -m pip download --no-deps --no-build-isolation --no-binary megablocks megablocks==0.7.0
tar -xf megablocks-0.7.0.tar.gz
# NVIDIA's CUDA-enabled torch build uses a Git revision in its version string.
# Use its actual CUDA build flag for the upstream packaging check.
sed -i "s/'cu' in torch.__version__/torch.version.cuda is not None/" megablocks-0.7.0/setup.py
python -m pip install --disable-pip-version-check --no-deps --no-build-isolation --upgrade --target /suite/moe_packages ./megablocks-0.7.0

# Upstream uses the newer generic AMP decorator names at package import time.
if ! python -c 'import torch; assert hasattr(torch.amp.autocast_mode,"custom_fwd")' 2>/dev/null; then
    sed -i -e "s/torch.amp.autocast_mode.custom_fwd(device_type='cuda')/torch.cuda.amp.custom_fwd/g" \
           -e "s/torch.amp.autocast_mode.custom_bwd(device_type='cuda')/torch.cuda.amp.custom_bwd/g" \
           /suite/moe_packages/megablocks/layers/{mlp,glu}.py
fi
