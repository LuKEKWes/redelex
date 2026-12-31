#!/bin/bash
#SBATCH --job-name=vn_h2h
#SBATCH --partition=gpufast
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=4
#SBATCH --mem-per-cpu=12G
#SBATCH --time=03:50:00
#SBATCH --array=0-49
#SBATCH --output=logs/%x_%A_%a.log

set -euo pipefail
ulimit -n 65536 2>/dev/null || ulimit -n 4096 2>/dev/null || true

# Activate local uv venv (keeps cu128 intact, avoids uv re-sync)
VENV_PATH="/mnt/personal/${USER}/redelex/.venv"
source "${VENV_PATH}/bin/activate"

# Keep caches on /mnt/personal and avoid offline HuggingFace stalls
export UV_CACHE_DIR="/mnt/personal/${USER}/.cache/uv"
export HF_HOME="/mnt/personal/${USER}/.cache/hf"
export REDELEX_CACHE_DIR="/mnt/personal/${USER}/.cache/redelex"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

DATASET="${DATASET:-rel-trial}"
TASK="${TASK:-study-outcome}"
CHANNELS="${CHANNELS:-64}"
BATCH_SIZE="${BATCH_SIZE:-256}"
NUM_NEIGHBORS="${NUM_NEIGHBORS:-64}"
EPOCHS="${EPOCHS:-15}"
LR="${LR:-3e-4}"
DROPOUT="${DROPOUT:-0.1}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-2}"

EXPERIMENT_ID="h2h_${DATASET}_${TASK}_${SLURM_ARRAY_JOB_ID}"
MLFLOW_TRACKING_URI="http://potato.felk.cvut.cz:2222"
MLFLOW_EXPERIMENT="novotl48_vn_head_to_head"

declare -a seeds=(42 43 44 45 46)

# 10 finalists: 7 on Gated backbone + 3 on GraphSAGE backbone
declare -a run_names=(
    "00_base_gated"
    "01_gl_global"
    "02_gl_schema"
    "03_gl_complete"
    "04_ml_k4_attn_gated"
    "05_ml_k4_mean_gated"
    "06_ml_k1_attn_add"
    "07_base_sage"
    "08_sage_gl_schema"
    "09_sage_ml_k4_attn"
)

declare -a extra_args=(
    "--conv_type gated --vn_application none"
    "--conv_type gated --vn_application batch_transform --scope global --num_vns 1 --vn_graph_type none --vn_scheme vn_g"
    "--conv_type gated --vn_application batch_transform --scope per_table --num_vns 1 --vn_graph_type schema --vn_scheme vn_g"
    "--conv_type gated --vn_application batch_transform --scope per_table --num_vns 1 --vn_graph_type complete --vn_scheme vn_g"
    "--conv_type gated --vn_application model_learnable --scope per_table --num_vns 4 --vn_read_mode attention --vn_write_mode gated --inter_table --vn_scheme vn_g"
    "--conv_type gated --vn_application model_learnable --scope per_table --num_vns 4 --vn_read_mode mean --vn_write_mode gated --inter_table --vn_scheme vn_g"
    "--conv_type gated --vn_application model_learnable --scope per_table --num_vns 1 --vn_read_mode attention --vn_write_mode add --inter_table --vn_scheme vn_g"
    "--conv_type sage --vn_application none"
    "--conv_type sage --vn_application batch_transform --scope per_table --num_vns 1 --vn_graph_type schema --vn_scheme vn_g"
    "--conv_type sage --vn_application model_learnable --scope per_table --num_vns 4 --vn_read_mode attention --vn_write_mode gated --inter_table --vn_scheme vn_g"
)

NUM_SEEDS=${#seeds[@]}
CFG_IDX=$(( SLURM_ARRAY_TASK_ID / NUM_SEEDS ))
SEED_IDX=$(( SLURM_ARRAY_TASK_ID % NUM_SEEDS ))

RUN_NAME="${run_names[$CFG_IDX]}"
EXTRA="${extra_args[$CFG_IDX]}"
SEED="${seeds[$SEED_IDX]}"

log_dir="logs/${EXPERIMENT_ID}/${RUN_NAME}_s${SEED}"
mkdir -p "${log_dir}" "results/${EXPERIMENT_ID}"

echo "Job: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} | Host: $(hostname) | Task: ${DATASET}/${TASK} | Run: ${RUN_NAME} | Seed: ${SEED}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

python -u -m experiments.virtual_nodes.run_experiment \
    --dataset "${DATASET}" \
    --task "${TASK}" \
    --tabular_model linear \
    --channels "${CHANNELS}" \
    --num_layers 2 \
    --num_neighbors "${NUM_NEIGHBORS}" \
    --mlp_norm layer_norm \
    --dropout "${DROPOUT}" \
    --epochs "${EPOCHS}" \
    --batch_size "${BATCH_SIZE}" \
    --lr "${LR}" \
    --weight_decay "${WEIGHT_DECAY}" \
    --grad_clip 1.0 \
    --num_workers "${SLURM_CPUS_PER_GPU}" \
    --seed "${SEED}" \
    --mlflow_uri "${MLFLOW_TRACKING_URI}" \
    --mlflow_experiment "${MLFLOW_EXPERIMENT}" \
    --run_name "${DATASET}_${TASK}_${RUN_NAME}_s${SEED}" \
    --output_json "results/${EXPERIMENT_ID}/${RUN_NAME}_s${SEED}.json" \
    ${EXTRA} &> "${log_dir}/run.log"