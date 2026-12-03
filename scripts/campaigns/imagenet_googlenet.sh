#!/bin/bash
# GoogLeNet on ImageNet with one of four trainers, on the GPUs you list:
#   IMAGENET_ROOT=/abs/path/imagenet-1k scripts/campaigns/imagenet_googlenet.sh sgd 0 1
#   IMAGENET_ROOT=/abs/path/imagenet-1k scripts/campaigns/imagenet_googlenet.sh dust 2 3
# Methods: sgd (the paper's recipe), snes, eggroll, dust. GPUs default to 0; several GPUs
# train data-parallel. Extra Hydra overrides go after `--`:
#   ... imagenet_googlenet.sh snes 0 -- dataset.num_workers=16
# The NE methods (snes, eggroll, dust) first tune population_size, init_std_multiplier and
# es_learning_rate with Optuna (tools/hpo.py: N_TRIALS short runs of HPO_GENERATIONS), then
# train the best settings for GENERATIONS once per seed in SEEDS. Rerunning resumes the study.
# Watch: scripts/tensorboard.sh, then open http://localhost:6006
# Output: outputs/runs/imagenet/<framework>_<method>/<algorithm>/{baseline,hpo}/seed_<n>/
#         (sgd -> baseline, NE -> hpo); study and trials under outputs/hpo/imagenet/
source "$(dirname "$0")/../lib/common.sh"
cd "$REPO_ROOT"
: "${IMAGENET_ROOT:?set IMAGENET_ROOT to the folder holding data/train-*.parquet}"

GENERATIONS=${GENERATIONS:-200000}
SEEDS=${SEEDS:-"0"}
HPO_SEED=${HPO_SEED:-0}
N_TRIALS=${N_TRIALS:-20}
# 10 validation readings per trial at the config's eval_every_gen=2000, for the pruner.
HPO_GENERATIONS=${HPO_GENERATIONS:-20000}
POPULATION_SIZE_MAX=${POPULATION_SIZE_MAX:-64}
# Must match the config's population_chunk: DUST only takes whole chunks.
POPULATION_CHUNK=8

method=$1; shift
gpus=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do gpus+=("$1"); shift; done
[ "${1:-}" = "--" ] && shift
gpu_list=$(IFS=,; echo "${gpus[*]:-0}")

case $method in
    sgd) exec $TRAIN --config-name imagenet_googlenet_sgd_exp dataset.root="$IMAGENET_ROOT" "gpus=[$gpu_list]" "$@" ;;
    snes|eggroll|dust) ;;
    *) echo "unknown method '$method' (sgd, snes, eggroll, dust)"; exit 1 ;;
esac

sets=(--set "dataset.root=$IMAGENET_ROOT" --set "gpus=[$gpu_list]")
for o in "$@"; do sets+=(--set "$o"); done

section "HPO search for $method ($N_TRIALS trials x $HPO_GENERATIONS generations)"
$HPO --config-name imagenet_googlenet_ne_exp --dataset imagenet --model jax/googlenet \
    --optimizer "jax/$method" \
    --n-trials "$N_TRIALS" --hpo-budget "$HPO_GENERATIONS" \
    --population-size-max "$POPULATION_SIZE_MAX" --population-size-step "$POPULATION_CHUNK" \
    --final-budget "$GENERATIONS" --seed "$HPO_SEED" --final-seeds "${SEEDS// /,}" \
    "${sets[@]}"

write_manifest "imagenet_googlenet_${method}_hpo" "generations=$GENERATIONS" "seeds=$SEEDS" \
    "hpo_seed=$HPO_SEED" "n_trials=$N_TRIALS" "hpo_generations=$HPO_GENERATIONS" \
    "population_size_max=$POPULATION_SIZE_MAX" "gpus=$gpu_list"
