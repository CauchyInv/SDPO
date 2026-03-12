#!/bin/bash
# SDPO-CoT: teacher actively generates CoT revision suggestions,
# student distills from teacher logits, teacher improves via REINFORCE++.
#
# Usage:
#   ./sdpo_cot.sh               # full training
#   ./sdpo_cot.sh --dry-run     # print commands only
#   ./sdpo_cot.sh --skip-install

DRY_RUN=false
SKIP_INSTALL=false

for arg in "$@"; do
    case $arg in
        --dry-run) DRY_RUN=true; echo "Dry run mode enabled." ;;
        --skip-install) SKIP_INSTALL=true; echo "Skipping pip install." ;;
    esac
done

# =============================================================================
# ENVIRONMENT SETUP (same as sdpo.sh)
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
export WANDB_MODE=disabled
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
# CONFIGURATION
# =============================================================================

CONFIG_NAME="sdpo_cot"
DATA_PATHS=(
    "datasets/lcb_v6"
)

# GPU split: student uses STUDENT_GPUS GPUs, teacher uses TEACHER_GPUS GPUs.
# CUDA_VISIBLE_DEVICES must cover ALL GPUs (student + teacher combined).
# Example: 8 total GPUs → student=4, teacher=4
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-"0,1,2,3,4,5,6,7"}
export CUDA_VISIBLE_DEVICES
N_TOTAL_GPUS=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
STUDENT_GPUS=$((N_TOTAL_GPUS / 2))
TEACHER_GPUS=$((N_TOTAL_GPUS / 2))
echo "Total GPUs: $N_TOTAL_GPUS  | Student: $STUDENT_GPUS  | Teacher: $TEACHER_GPUS"

# Sweep Parameters
TRAIN_BATCH_SIZES=(32)
ROLLOUT_BATCH_SIZES=(8)
STUDENT_LRS=(1e-6)
TEACHER_LRS=(1e-6)
OUTER_LOOP_INTERVALS=(10)
ALPHAS=(1.0)
INCLUDE_REWARD_SIGNALS=(false)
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

    local log_dir="$HOME/output/SDPO-CoT"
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
for STUDENT_LR in "${STUDENT_LRS[@]}"; do
for TEACHER_LR in "${TEACHER_LRS[@]}"; do
for OUTER_LOOP_INTERVAL in "${OUTER_LOOP_INTERVALS[@]}"; do
for ALPHA in "${ALPHAS[@]}"; do
for INCLUDE_REWARD_SIGNAL in "${INCLUDE_REWARD_SIGNALS[@]}"; do
for MODEL_PATH in "${MODEL_PATHS[@]}"; do
for DATA_PATH in "${DATA_PATHS[@]}"; do

    MODEL_NAME=$(echo "$MODEL_PATH" | tr '/' '-')
    EXP_NAME="SDPO-CoT-train${TRAIN_BATCH_SIZE}-rollout${ROLLOUT_BATCH_SIZE}-slr${STUDENT_LR}-tlr${TEACHER_LR}-oi${OUTER_LOOP_INTERVAL}-alpha${ALPHA}-${MODEL_NAME}"

    ARGS="data.train_batch_size=$TRAIN_BATCH_SIZE \
trainer.group_name=SDPO-CoT \
trainer.logger=[\"console\"] \
trainer.project_name=$WANDB_PROJECT \
trainer.experiment_name=$EXP_NAME \
trainer.n_gpus_per_node=$STUDENT_GPUS \
trainer.nnodes=1 \
actor_rollout_ref.rollout.n=$ROLLOUT_BATCH_SIZE \
actor_rollout_ref.model.path=$MODEL_PATH \
actor_rollout_ref.actor.optim.lr=$STUDENT_LR \
actor_rollout_ref.actor.optim.lr_warmup_steps=0 \
actor_rollout_ref.actor.ppo_mini_batch_size=1 \
actor_rollout_ref.actor.self_distillation.alpha=$ALPHA \
actor_rollout_ref.actor.self_distillation.distillation_topk=20 \
actor_rollout_ref.actor.cot_teacher.outer_loop_interval=$OUTER_LOOP_INTERVAL \
actor_rollout_ref.actor.cot_teacher.include_reward_signal=$INCLUDE_REWARD_SIGNAL \
actor_rollout_ref.rollout.val_kwargs.n=4 \
teacher.actor.optim.lr=$TEACHER_LR \
teacher.n_gpus_per_node=$TEACHER_GPUS \
teacher.nnodes=1"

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
