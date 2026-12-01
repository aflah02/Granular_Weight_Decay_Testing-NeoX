#!/usr/bin/env bash
set -euo pipefail
suite=/checkout/logs/weight_decay_exclude_testing
cd "$(mktemp -d /tmp/weight-decay-XXXXXX)"
cp -a /checkout/megatron .
ln -s /checkout/{configs,tests,eval_tasks,tools,train.py} .
mkdir -p /tmp/.triton/autotune
export GIT_DIR=/checkout/.git GIT_WORK_TREE=/checkout
export PYTHONPATH="$PWD:$suite/moe_packages:/checkout"
python "$suite/matrix.py" "$@"
