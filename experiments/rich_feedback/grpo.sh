#!/bin/bash
# Usage: ./train_baseline_grpo_direct.sh [--dry-run] [--skip-install]

DRY_RUN=false
SKIP_INSTALL=false

for arg in "$@"; do
    case $arg in
        --dry-run) DRY_RUN=true; echo "Dry run mode enabled." ;;
        --skip-install) SKIP_INSTALL=true; echo "Skipping pip install." ;;
    esac
done

# =============================================================================
# ENVIRONMENT SETUP
# =============================================================================

unset http_proxy
unset https_proxy
unset all_proxy
unset HTTP_PROXY
unset HTTPS_PROXY
unset ALL_PROXY
export no_proxy="127.0.0.1,localhost"
export NO_PROXY="127.0.0.1,localhost"
export HOME=/hyk/algorithm_new/qinghua/yueyang
export SDPO_ROOT="$HOME/SDPO"
export HF_ENDPOINT=https://hf-mirror.com
export WANDB_BASE_URL=https://api.bandw.top
export WANDB_API_KEY=3e0863e2d8f819730b85529bd24b3ebbb96d0eb3
export WANDB_MODE=offline
export WANDB_PROJECT="sdpo"
export WANDB_CONSOLE=off 
export VLLM_ATTENTION_BACKEND=FLASHINFER
export RAY_memory_monitor_refresh_ms=0
export OMP_NUM_THREADS=1
export PYTHONPATH=$SDPO_ROOT:$PYTHONPATH
export HYDRA_FULL_ERROR=1
export RAY_LOGGING_LEVEL=ERROR
export VLLM_LOGGING_LEVEL=ERROR
export PYTHONWARNINGS=ignore

# =============================================================================
# CONFIGURATION
# =============================================================================

CONFIG_NAME="baseline_grpo"
DATA_PATHS=(
    "datasets/lcb_v6"
)

# 指定使用哪几张卡，例如 0,1,2,3
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-"0,1,2,3"}
export CUDA_VISIBLE_DEVICES
N_GPUS=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)

# Sweep Parameters
TRAIN_BATCH_SIZES=(32)
ROLLOUT_BATCH_SIZES=(8)
MINI_BATCH_SIZES=(8)
LRS=(1e-6)
MODEL_PATHS=(
    "/hyk/algorithm_new/qinghua/yueyang/LUFFY/models_qwen3_8B"
)

# =============================================================================
# DEPENDENCY INSTALL
# =============================================================================

if [ "$SKIP_INSTALL" = false ] && [ "$DRY_RUN" = false ]; then
    echo "Installing dependencies..."
    pip install word2number latex2sympy2 "math-verify[antlr4_9_3]==0.8.0"
    pip install -e "$SDPO_ROOT"
    pip install --upgrade wandb
fi

# =============================================================================
# RUN FUNCTION
# =============================================================================

run_training() {
    local exp_name="$1"
    local script_args="$2"
    local data_path="$3"

    local log_dir="$HOME/output/SDPO"
    mkdir -p "$log_dir"

    local log_file="$log_dir/${exp_name}.log"
    local err_file="$log_dir/${exp_name}.err"

    local run_cmd="bash $SDPO_ROOT/training/verl_training.sh $exp_name $CONFIG_NAME $data_path $script_args"

    if [ "$DRY_RUN" = true ]; then
        echo "----------------------------------------------------------------"
        echo "Would run job: $exp_name"
        echo "CMD: $run_cmd"
        echo "LOG: $log_file"
    else
        echo "================================================================"
        echo "Starting: $exp_name"
        echo "Log  => $log_file"
        echo "Err  => $err_file"
        echo "================================================================"
        bash -c "$run_cmd" 2> >(tee "$err_file" >&2) | tee "$log_file"
    fi
}

# =============================================================================
# MAIN SWEEP LOOP
# =============================================================================

for TRAIN_BATCH_SIZE in "${TRAIN_BATCH_SIZES[@]}"; do
for ROLLOUT_BATCH_SIZE in "${ROLLOUT_BATCH_SIZES[@]}"; do
for LR in "${LRS[@]}"; do
for MODEL_PATH in "${MODEL_PATHS[@]}"; do
for MINI_BATCH_SIZE in "${MINI_BATCH_SIZES[@]}"; do
for DATA_PATH in "${DATA_PATHS[@]}"; do

    EXP_NAME="FINAL-GRPO-mbs-${MINI_BATCH_SIZE}-train${TRAIN_BATCH_SIZE}-rollout${ROLLOUT_BATCH_SIZE}-lr${LR}-model${MODEL_PATH}"

    ARGS="data.train_batch_size=$TRAIN_BATCH_SIZE \
trainer.group_name=GRPO-rich-feedback \
trainer.logger=[\"console\",\"wandb\"] \
trainer.project_name=$WANDB_PROJECT \
trainer.experiment_name=$EXP_NAME \
trainer.n_gpus_per_node=$N_GPUS \
trainer.nnodes=1 \
actor_rollout_ref.actor.optim.lr_warmup_steps=0 \
actor_rollout_ref.rollout.n=$ROLLOUT_BATCH_SIZE \
actor_rollout_ref.actor.optim.lr=$LR \
actor_rollout_ref.actor.ppo_mini_batch_size=$MINI_BATCH_SIZE \
actor_rollout_ref.model.path=$MODEL_PATH \
algorithm.rollout_correction.rollout_is=token \
actor_rollout_ref.rollout.val_kwargs.n=4"

    run_training "$EXP_NAME" "$ARGS" "$DATA_PATH"

done
done
done
done
done
done