#!/bin/bash
# Usage: ./train_direct.sh [--dry-run] [--skip-install]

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

export VLLM_ATTENTION_BACKEND=FLASHINFER
export RAY_memory_monitor_refresh_ms=0
export OMP_NUM_THREADS=1
export PYTHONPATH=$SDPO_ROOT:$PYTHONPATH
export HYDRA_FULL_ERROR=1
export RAY_LOGGING_LEVEL=ERROR
export VLLM_LOGGING_LEVEL=ERROR
export PYTHONWARNINGS=ignore

# =============================================================================
# CONFIGURATION  (与 run_sdpo.sh 保持一致，按需修改)
# =============================================================================

CONFIG_NAME="sdpo"
DATA_PATHS=(
    "datasets/lcb_v6"
)

# 指定使用哪几张卡，例如 0,1,2,3,4,5,6,7
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-"0,1,2,3,4,5,6,7"}
export CUDA_VISIBLE_DEVICES
N_GPUS=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)

# Sweep Parameters
TRAIN_BATCH_SIZES=(32)
ROLLOUT_BATCH_SIZES=(8)
LRS=(1e-6)
LAMBDAS=(0.0)
CLIP_ADV_HIGHS=(null)
DONTS_REPROMPT_ON_SELF_SUCCESSS=(True)
ALPHAS=(1.0)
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
        # 直接运行，stdout/stderr 同时写文件并打印到终端
        bash -c "$run_cmd" 2> >(tee "$err_file" >&2) | tee "$log_file"
    fi
}

# =============================================================================
# MAIN SWEEP LOOP
# =============================================================================

for TRAIN_BATCH_SIZE in "${TRAIN_BATCH_SIZES[@]}"; do
for ROLLOUT_BATCH_SIZE in "${ROLLOUT_BATCH_SIZES[@]}"; do
for LR in "${LRS[@]}"; do
for LAMBDA in "${LAMBDAS[@]}"; do
for CLIP_ADV_HIGH in "${CLIP_ADV_HIGHS[@]}"; do
for DONTS_REPROMPT_ON_SELF_SUCCESS in "${DONTS_REPROMPT_ON_SELF_SUCCESSS[@]}"; do
for MODEL_PATH in "${MODEL_PATHS[@]}"; do
for ALPHA in "${ALPHAS[@]}"; do
for DATA_PATH in "${DATA_PATHS[@]}"; do

    MODEL_NAME=$(echo "$MODEL_PATH" | tr '/' '-')
    EXP_NAME="FINAL-SDPO-train${TRAIN_BATCH_SIZE}-alpha${ALPHA}-rollout${ROLLOUT_BATCH_SIZE}-lr${LR}-lambda${LAMBDA}-clip_adv_high${CLIP_ADV_HIGH}-dross${DONTS_REPROMPT_ON_SELF_SUCCESS}-${MODEL_NAME}"

    ARGS="data.train_batch_size=$TRAIN_BATCH_SIZE \
trainer.group_name=SDPO-rich-feedback \
trainer.logger=[\"console\",\"wandb\"] \
trainer.project_name=$WANDB_PROJECT \
trainer.experiment_name=$EXP_NAME \
trainer.n_gpus_per_node=$N_GPUS \
trainer.nnodes=1 \
actor_rollout_ref.rollout.n=$ROLLOUT_BATCH_SIZE \
actor_rollout_ref.model.path=$MODEL_PATH \
actor_rollout_ref.actor.optim.lr=$LR \
actor_rollout_ref.actor.ppo_mini_batch_size=1 \
actor_rollout_ref.actor.self_distillation.distillation_topk=20 \
algorithm.rollout_correction.rollout_is=token \
actor_rollout_ref.actor.self_distillation.dont_reprompt_on_self_success=${DONTS_REPROMPT_ON_SELF_SUCCESS} \
actor_rollout_ref.actor.self_distillation.alpha=$ALPHA \
actor_rollout_ref.actor.self_distillation.teacher_update_rate=0.01 \
actor_rollout_ref.actor.optim.lr_warmup_steps=0 \
actor_rollout_ref.rollout.val_kwargs.n=4"\


    run_training "$EXP_NAME" "$ARGS" "$DATA_PATH"

done
done
done
done
done
done
done
done
done