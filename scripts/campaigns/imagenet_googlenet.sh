#!/bin/bash
# GoogLeNet on ImageNet with one of four trainers, on the GPUs you list:
#   IMAGENET_ROOT=/abs/path/imagenet-1k scripts/campaigns/imagenet_googlenet.sh sgd 0 1
#   IMAGENET_ROOT=/abs/path/imagenet-1k scripts/campaigns/imagenet_googlenet.sh dust 2 3
# Methods: sgd (the paper's recipe), snes, eggroll, dust. GPUs default to 0; several GPUs
# train data-parallel. Extra Hydra overrides go after `--`:
#   ... imagenet_googlenet.sh snes 0 -- es_learning_rate=0.01 dataset.num_workers=16
# Watch: scripts/tensorboard.sh, then open http://localhost:6006
# Output: outputs/runs/imagenet/<framework>_<method>/<algorithm>/baseline/seed_0/
source "$(dirname "$0")/../lib/common.sh"
cd "$REPO_ROOT"
: "${IMAGENET_ROOT:?set IMAGENET_ROOT to the folder holding data/train-*.parquet}"

method=$1; shift
gpus=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do gpus+=("$1"); shift; done
[ "${1:-}" = "--" ] && shift
gpu_list=$(IFS=,; echo "${gpus[*]:-0}")

case $method in
    sgd) args=(--config-name imagenet_googlenet_sgd_exp) ;;
    # Per-method learning rates; sources in the notes page, "Training setups".
    snes) args=(--config-name imagenet_googlenet_ne_exp optimizer=jax/snes es_learning_rate=0.05) ;;
    eggroll|dust) args=(--config-name imagenet_googlenet_ne_exp optimizer=jax/$method es_learning_rate=0.01) ;;
    *) echo "unknown method '$method' (sgd, snes, eggroll, dust)"; exit 1 ;;
esac
$TRAIN "${args[@]}" dataset.root="$IMAGENET_ROOT" "gpus=[$gpu_list]" "$@"
