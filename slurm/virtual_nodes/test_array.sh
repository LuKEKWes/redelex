#!/bin/bash
#SBATCH --job-name=vn_smoke_test
#SBATCH --partition=gpufast
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=3
#SBATCH --mem-per-cpu=8G
#SBATCH --time=00:20:00
#SBATCH --array=0-3

set -euo pipefail

# Activate local uv venv (keeps cu128 intact, avoids uv re-sync)
VENV_PATH="/mnt/personal/${USER}/redelex/.venv"
source "${VENV_PATH}/bin/activate"

# Keep caches on /mnt/personal and avoid offline HuggingFace stalls
export UV_CACHE_DIR="/mnt/personal/${USER}/.cache/uv"
export HF_HOME="/mnt/personal/${USER}/.cache/hf"
export REDELEX_CACHE_DIR="/mnt/personal/${USER}/.cache/redelex"
export RELBENCH_CACHE_DIR="/mnt/personal/${USER}/.cache/relbench"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

EXPERIMENT_NAME="vn_smoke_test"
EXPERIMENT_ID="${EXPERIMENT_NAME}_${SLURM_ARRAY_JOB_ID}"

# Switch to "http://potato.felk.cvut.cz:2222" once Jakub confirms / curl succeeds
# MLFLOW_TRACKING_URI="file:///mnt/personal/${USER}/redelex/mlruns"
MLFLOW_TRACKING_URI="http://potato.felk.cvut.cz:2222"

DATASET="rel-f1"
TASK="driver-top3"

declare -a run_names=(
    "0_baseline_gated"
    "1_graph_global_vng"
    "2_graph_schema_vng"
    "3_model_attn_gated_inter"
)

declare -a extra_args=(
    "--vn_application none"
    "--vn_application batch_transform --scope global --num_vns 1 --vn_graph_type none --vn_scheme vn_g"
    "--vn_application batch_transform --scope per_table --num_vns 1 --vn_graph_type schema --vn_scheme vn_g"
    "--vn_application model_learnable --scope per_table --num_vns 1 --vn_read_mode attention --vn_write_mode gated --inter_table --vn_scheme vn_g"
)

RUN_NAME="${run_names[$SLURM_ARRAY_TASK_ID]}"
EXTRA="${extra_args[$SLURM_ARRAY_TASK_ID]}"

log_dir="logs/${EXPERIMENT_ID}/${DATASET}_${TASK}_${RUN_NAME}"
mkdir -p "${log_dir}" "results/${EXPERIMENT_ID}"

echo "Job: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} | Host: $(hostname) | Run: ${RUN_NAME}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

python -u -m experiments.virtual_nodes.run_experiment \
    --dataset "${DATASET}" \
    --task "${TASK}" \
    --conv_type gated \
    --tabular_model linear \
    --mlp_norm layer_norm \
    --epochs 5 \
    --batch_size 128 \
    --lr 3e-4 \
    --weight_decay 1e-4 \
    --num_workers "${SLURM_CPUS_PER_GPU}" \
    --seed 42 \
    --mlflow_uri "${MLFLOW_TRACKING_URI}" \
    --mlflow_experiment "novotl48_${EXPERIMENT_NAME}" \
    --run_name "${EXPERIMENT_ID}_${RUN_NAME}" \
    --output_json "results/${EXPERIMENT_ID}/${RUN_NAME}.json" \
    ${EXTRA} &> "${log_dir}/run.log"