#!/bin/bash
#SBATCH --job-name=abl_gl
#SBATCH --partition=gpufast
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=4
#SBATCH --mem-per-cpu=12G
#SBATCH --time=02:00:00
#SBATCH --array=0-41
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
NODES_PER_VN="${NODES_PER_VN:-50000}"

EXPERIMENT_NAME="abl_gl_${DATASET}_${TASK}"
EXPERIMENT_ID="${EXPERIMENT_NAME}_${SLURM_ARRAY_JOB_ID}"
MLFLOW_TRACKING_URI="http://potato.felk.cvut.cz:2222"

declare -a seeds=(42 43 44)

declare -a run_names=(
    "00_base_gated"
    "01_gl_global_k1_vng"
    "02_gl_pt_k1_none_vng"
    "03_gl_pt_k1_schema_vng"
    "04_gl_pt_k1_complete_vng"
    "05_gl_global_k1_vn"
    "06_gl_pt_k1_schema_vn"
    "07_gl_pt_k1_complete_vn"
    "08_gl_pt_k4_schema_part"
    "09_gl_pt_k4_schema_all"
    "10_gl_pt_ratio_k4_schema"
    "11_gl_pt_sqrt_k4_schema"
    "12_gl_pt_k1_complete_do25"
    "13_gl_pt_k1_schema_do25"
)

declare -a extra_args=(
    "--conv_type gated --vn_application none"
    "--conv_type gated --vn_application batch_transform --scope global --num_vns 1 --vn_graph_type none --vn_scheme vn_g"
    "--conv_type gated --vn_application batch_transform --scope per_table --num_vns 1 --vn_graph_type none --vn_scheme vn_g"
    "--conv_type gated --vn_application batch_transform --scope per_table --num_vns 1 --vn_graph_type schema --vn_scheme vn_g"
    "--conv_type gated --vn_application batch_transform --scope per_table --num_vns 1 --vn_graph_type complete --vn_scheme vn_g"
    "--conv_type gated --vn_application batch_transform --scope global --num_vns 1 --vn_graph_type none --vn_scheme vn"
    "--conv_type gated --vn_application batch_transform --scope per_table --num_vns 1 --vn_graph_type schema --vn_scheme vn"
    "--conv_type gated --vn_application batch_transform --scope per_table --num_vns 1 --vn_graph_type complete --vn_scheme vn"
    "--conv_type gated --vn_application batch_transform --scope per_table --num_vns 4 --vn_graph_type schema --node_connectivity partition --vn_scheme vn_g"
    "--conv_type gated --vn_application batch_transform --scope per_table --num_vns 4 --vn_graph_type schema --node_connectivity all --vn_scheme vn_g"
    "--conv_type gated --vn_application batch_transform --scope per_table --num_vns 4 --vn_count_strategy ratio --nodes_per_vn ${NODES_PER_VN} --vn_graph_type schema --node_connectivity partition --vn_scheme vn_g"
    "--conv_type gated --vn_application batch_transform --scope per_table --num_vns 4 --vn_count_strategy sqrt --nodes_per_vn ${NODES_PER_VN} --vn_graph_type schema --node_connectivity partition --vn_scheme vn_g"
    "--conv_type gated --vn_application batch_transform --scope per_table --num_vns 1 --vn_graph_type complete --vn_scheme vn_g --dropout 0.25"
    "--conv_type gated --vn_application batch_transform --scope per_table --num_vns 1 --vn_graph_type schema --vn_scheme vn_g --dropout 0.25"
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
    --weight_decay 1e-2 \
    --grad_clip 1.0 \
    --num_workers "${SLURM_CPUS_PER_GPU}" \
    --seed "${SEED}" \
    --mlflow_uri "${MLFLOW_TRACKING_URI}" \
    --mlflow_experiment "novotl48_${EXPERIMENT_NAME}" \
    --run_name "${RUN_NAME}_s${SEED}_${SLURM_ARRAY_JOB_ID}" \
    --output_json "results/${EXPERIMENT_ID}/${RUN_NAME}_s${SEED}.json" \
    ${EXTRA} &> "${log_dir}/run.log"