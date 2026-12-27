#!/bin/bash
#SBATCH --job-name=vn_mirrored
#SBATCH --partition=gpufast
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=3
#SBATCH --mem-per-cpu=8G
#SBATCH --time=00:30:00
#SBATCH --array=0-38

set -euo pipefail

# Activate local uv venv (keeps cu128 intact, avoids uv re-sync)
VENV_PATH="/mnt/personal/${USER}/redelex/.venv"
source "${VENV_PATH}/bin/activate"

# Keep caches on /mnt/personal and avoid offline HuggingFace stalls
export UV_CACHE_DIR="/mnt/personal/${USER}/.cache/uv"
export HF_HOME="/mnt/personal/${USER}/.cache/hf"
export REDELEX_CACHE_DIR="/mnt/personal/${USER}/.cache/redelex"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

DATASET="${DATASET:-rel-f1}"
TASK="${TASK:-driver-top3}"

EXPERIMENT_NAME="vn_mirrored_${DATASET}_${TASK}"
EXPERIMENT_ID="${EXPERIMENT_NAME}_${SLURM_ARRAY_JOB_ID}"

MLFLOW_TRACKING_URI="http://potato.felk.cvut.cz:2222"

declare -a seeds=(42 43 44)

# 13 mirrored configurations: Baselines + Graph-Level (batch_transform) vs Model-Level (model_learnable)
declare -a run_names=(
    "00_base_gated"
    "01_base_sage"
    "02_gl_global_k1"
    "03_ml_global_k1"
    "04_gl_pt_k1_none"
    "05_ml_pt_k1_nointer"
    "06_gl_pt_k1_schema"
    "07_gl_pt_k1_complete"
    "08_ml_pt_k1_inter"
    "09_gl_pt_k4_schema"
    "10_ml_pt_k4_inter"
    "11_gl_pt_ratio_k4"
    "12_ml_pt_ratio_k4"
)

declare -a extra_args=(
    "--conv_type gated --vn_application none"
    "--conv_type sage --vn_application none"
    "--conv_type gated --vn_application batch_transform --scope global --num_vns 1 --vn_graph_type none --vn_scheme vn_g"
    "--conv_type gated --vn_application model_learnable --scope global --num_vns 1 --vn_read_mode attention --vn_write_mode gated --vn_scheme vn_g"
    "--conv_type gated --vn_application batch_transform --scope per_table --num_vns 1 --vn_graph_type none --vn_scheme vn_g"
    "--conv_type gated --vn_application model_learnable --scope per_table --num_vns 1 --vn_read_mode attention --vn_write_mode gated --vn_scheme vn_g"
    "--conv_type gated --vn_application batch_transform --scope per_table --num_vns 1 --vn_graph_type schema --vn_scheme vn_g"
    "--conv_type gated --vn_application batch_transform --scope per_table --num_vns 1 --vn_graph_type complete --vn_scheme vn_g"
    "--conv_type gated --vn_application model_learnable --scope per_table --num_vns 1 --vn_read_mode attention --vn_write_mode gated --inter_table --vn_scheme vn_g"
    "--conv_type gated --vn_application batch_transform --scope per_table --num_vns 4 --vn_graph_type schema --node_connectivity partition --vn_scheme vn_g"
    "--conv_type gated --vn_application model_learnable --scope per_table --num_vns 4 --vn_read_mode attention --vn_write_mode gated --inter_table --vn_scheme vn_g"
    "--conv_type gated --vn_application batch_transform --scope per_table --num_vns 4 --vn_count_strategy ratio --nodes_per_vn 5000 --vn_graph_type schema --node_connectivity partition --vn_scheme vn_g"
    "--conv_type gated --vn_application model_learnable --scope per_table --num_vns 4 --vn_count_strategy ratio --nodes_per_vn 5000 --vn_read_mode attention --vn_write_mode gated --inter_table --vn_scheme vn_g"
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
    --channels 64 \
    --num_layers 2 \
    --num_neighbors 32 \
    --mlp_norm layer_norm \
    --dropout 0.1 \
    --epochs 25 \
    --batch_size 128 \
    --lr 3e-4 \
    --weight_decay 1e-2 \
    --grad_clip 1.0 \
    --num_workers "${SLURM_CPUS_PER_GPU}" \
    --seed "${SEED}" \
    --mlflow_uri "${MLFLOW_TRACKING_URI}" \
    --mlflow_experiment "novotl48_${EXPERIMENT_NAME}" \
    --run_name "${RUN_NAME}_s${SEED}_${SLURM_ARRAY_JOB_ID}" \
    --output_json "results/${EXPERIMENT_ID}/${RUN_NAME}_s${SEED}.json" \
    ${EXTRA} &> "${log_dir}/run.log"
