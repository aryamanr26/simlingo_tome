#!/bin/bash
#SBATCH --job-name=slv2_mcity
#SBATCH --nodes=1
#SBATCH --time=1-00:00
#SBATCH --gres=gpu:l40s:8
#SBATCH --cpus-per-task=64
#SBATCH --output=eval_results/train_logs/slv2_mcity_%j.out
#SBATCH --error=eval_results/train_logs/slv2_mcity_%j.err
#SBATCH --partition=mcity_project-l40s
#
# Driving-only fine-tune of Simlingo on an Mcity PDM-Lite collection.
#
# Works two ways:
#   (a) `sbatch scripts/finetune_simlingo_mcity.sh` on Slurm (single node, multi-GPU).
#   (b) `bash  scripts/finetune_simlingo_mcity.sh`  on a grabbed interactive node.
#
# Override the main knobs via env vars. Required:
#   MCITY_DATASET_DIR   e.g. database/simlingo_mcity_pilot_2026_04_17
#   MCITY_PRETRAINED_CKPT  path to pretrained Simlingo checkpoint (.pt or deepspeed dir)
#
# Optional:
#   MCITY_EXPERIMENT_NAME   (default: simlingo_mcity_driving)
#   MCITY_BATCH_SIZE        (default: 6 ; lower if OOM on l40s)
#   MCITY_GPUS              (default: auto from $SLURM_GPUS_ON_NODE or nvidia-smi)
#   MCITY_MAX_EPOCHS        (default: 15)
#   MCITY_SEED              (default: 1)
#   MCITY_NUM_WORKERS       (default: 8)
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Prefer project env, but don't fail if not present (interactive node may already have it).
if [[ -f "${REPO_ROOT}/scripts/common_env.sh" ]]; then
    # shellcheck disable=SC1091
    source "${REPO_ROOT}/scripts/common_env.sh"
fi

MCITY_DATASET_DIR="${MCITY_DATASET_DIR:?Set MCITY_DATASET_DIR to the collected mcity dataset root (e.g. database/simlingo_mcity_pilot_2026_04_17)}"
MCITY_PRETRAINED_CKPT="${MCITY_PRETRAINED_CKPT:?Set MCITY_PRETRAINED_CKPT to the pretrained Simlingo checkpoint path}"

MCITY_EXPERIMENT_NAME="${MCITY_EXPERIMENT_NAME:-simlingo_mcity_driving}"
MCITY_BATCH_SIZE="${MCITY_BATCH_SIZE:-6}"
MCITY_MAX_EPOCHS="${MCITY_MAX_EPOCHS:-15}"
MCITY_SEED="${MCITY_SEED:-1}"
MCITY_NUM_WORKERS="${MCITY_NUM_WORKERS:-8}"

# GPU count detection.
if [[ -n "${MCITY_GPUS:-}" ]]; then
    GPUS_TO_USE="${MCITY_GPUS}"
elif [[ -n "${SLURM_GPUS_ON_NODE:-}" ]]; then
    GPUS_TO_USE="${SLURM_GPUS_ON_NODE}"
elif command -v nvidia-smi >/dev/null 2>&1; then
    GPUS_TO_USE="$(nvidia-smi -L | wc -l | tr -d ' ')"
else
    GPUS_TO_USE=1
fi

# Training environment.
cd "${REPO_ROOT}"
export CARLA_ROOT="${CARLA_ROOT:-/scratch/mcity_project_root/mcity_project/aryamanr/carla}"
export PYTHONPATH="${CARLA_ROOT}/PythonAPI/carla:${PYTHONPATH:-}"
export WORK_DIR="${REPO_ROOT}"
export PYTHONPATH="${PYTHONPATH}:${WORK_DIR}"

export MASTER_ADDR="${MASTER_ADDR:-localhost}"
export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${MCITY_NUM_WORKERS}}"
export OPENBLAS_NUM_THREADS=1
export WANDB__SERVICE_WAIT=300

RUN_NAME="${MCITY_EXPERIMENT_NAME}_seed${MCITY_SEED}"

echo "=========================================="
echo "Mcity driving-only finetune"
echo "  dataset_dir:        ${MCITY_DATASET_DIR}"
echo "  pretrained ckpt:    ${MCITY_PRETRAINED_CKPT}"
echo "  experiment name:    ${RUN_NAME}"
echo "  batch_size:         ${MCITY_BATCH_SIZE}"
echo "  gpus:               ${GPUS_TO_USE}"
echo "  max_epochs:         ${MCITY_MAX_EPOCHS}"
echo "  seed:               ${MCITY_SEED}"
echo "=========================================="

# Overrides:
#   - carla_no_buckets data module so we don't depend on a bucket_stats dump.
#   - drop dreamer/qa/insteval datasets so the datamodule is driving-only.
#   - turn off commentary and VQA loading in BaseDataset.
#   - use_town13=False + use_old_towns=False selects routes_training for train and
#     routes_validation for val (see dataset_base.py).
#   - img_shift_augmentation=False is recommended when we don't have an augmented
#     camera stream in the mcity data yet; set =True once you add one.

python simlingo_training/train.py \
    experiment=simlingo_seed1 \
    data_module=carla_no_buckets \
    ~data_module.dreamer_dataset \
    ~data_module.qa_dataset \
    ~data_module.insteval_dataset \
    data_module.base_dataset.data_path="${MCITY_DATASET_DIR}" \
    data_module.base_dataset.use_commentary=False \
    data_module.base_dataset.use_qa=False \
    data_module.base_dataset.use_town13=False \
    data_module.base_dataset.use_old_towns=False \
    data_module.base_dataset.use_only_old_towns=False \
    data_module.base_dataset.img_shift_augmentation=False \
    data_module.batch_size="${MCITY_BATCH_SIZE}" \
    data_module.num_workers="${MCITY_NUM_WORKERS}" \
    gpus="${GPUS_TO_USE}" \
    seed="${MCITY_SEED}" \
    max_epochs="${MCITY_MAX_EPOCHS}" \
    name="${RUN_NAME}" \
    checkpoint="${MCITY_PRETRAINED_CKPT}"
