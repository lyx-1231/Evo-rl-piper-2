#!/usr/bin/env bash
# End-to-end RECAP iteration script for RoboTwin `place_empty_cup` (G2 or G3).
# Reuses existing Evo-RL scripts without modifying any existing source files.
#
# Hyperparameters aligned with existing real-world kettle RECAP configs:
#   - Value training : pistar06, bf16, grad_ckpt=true, batch_size=32, steps=10000, save_freq=5000
#   - Value infer    : acp.enable=true, acp.n_step=50, acp.positive_ratio=0.3
#   - Policy training: pi05, bf16, grad_ckpt=true, batch_size=16, steps=20000, save_freq=5000,
#                      acp.enable=true, acp.indicator_dropout_prob=0.3
#
# Usage:
#   bash scripts/robotwin_bench/run_recap_iteration.sh g2
#   bash scripts/robotwin_bench/run_recap_iteration.sh g3

set -euo pipefail

GROUP="${1:-}"
if [[ "${GROUP}" != "g2" && "${GROUP}" != "g3" ]]; then
  echo "Usage: bash $0 <g2|g3>"
  exit 1
fi

INIT_DATASET="${INIT_DATASET:-rt_cup_init30}"
ROLLOUT_DATASET="${ROLLOUT_DATASET:-rt_cup_${GROUP}_rollout}"
MERGED_DATASET="rt_cup_${GROUP}_merged"
G0_POLICY_PATH="${G0_POLICY_PATH:-outputs/train/rt_cup_pi05_g0/checkpoints/last/pretrained_model}"

VF_STEPS="${VF_STEPS:-10000}"
POLICY_STEPS="${POLICY_STEPS:-20000}"
VF_BATCH_SIZE="${VF_BATCH_SIZE:-32}"
POLICY_BATCH_SIZE="${POLICY_BATCH_SIZE:-16}"
ACP_N_STEP="${ACP_N_STEP:-50}"
ACP_POS_RATIO="${ACP_POS_RATIO:-0.3}"
TAG="round1"

VF_OUT="outputs/value_train/rt_cup_${GROUP}_vf_${TAG}"
VF_INFER_OUT="outputs/value_infer/rt_cup_${GROUP}_vf_${TAG}"
POLICY_OUT="outputs/train/rt_cup_${GROUP}_pi05_${TAG}"

echo "=== [1/5] Finalizing intervention mask (G3 only) ==="
if [[ "${GROUP}" == "g3" ]]; then
  python scripts/finalize_recovery_intervention_labels.py \
    --dataset "./datas/${ROLLOUT_DATASET}"
fi

echo "=== [2/5] Merging ${INIT_DATASET} + ${ROLLOUT_DATASET} -> ${MERGED_DATASET} ==="
python scripts/merge_lerobot_datasets_safe.py \
  --root ./datas \
  --sources "${INIT_DATASET}" "${ROLLOUT_DATASET}" \
  --output-repo-id "${MERGED_DATASET}"

echo "=== [3/5] Training Value Model (pistar06) ==="
lerobot-value-train \
  --dataset.repo_id="local/${MERGED_DATASET}" \
  --dataset.root="./datas/${MERGED_DATASET}" \
  --value.type=pistar06 \
  --value.dtype=bfloat16 \
  --value.use_gradient_checkpointing=true \
  --batch_size="${VF_BATCH_SIZE}" \
  --steps="${VF_STEPS}" \
  --save_freq=5000 \
  --targets.success_field=episode_success \
  --targets.default_success=failure \
  --output_dir="${VF_OUT}" \
  --job_name="rt_cup_${GROUP}_vf_${TAG}" \
  --wandb.enable=true \
  --wandb.mode=offline

echo "=== [4/5] Running Value Inference & Writing ACP Indicators ==="
lerobot-value-infer \
  --dataset.repo_id="local/${MERGED_DATASET}" \
  --dataset.root="./datas/${MERGED_DATASET}" \
  --inference.checkpoint_path="${VF_OUT}/checkpoints/last/pretrained_model" \
  --runtime.device=cuda \
  --runtime.batch_size=64 \
  --acp.enable=true \
  --acp.n_step="${ACP_N_STEP}" \
  --acp.positive_ratio="${ACP_POS_RATIO}" \
  --acp.value_field="complementary_info.value_${TAG}" \
  --acp.advantage_field="complementary_info.advantage_${TAG}" \
  --acp.indicator_field="complementary_info.acp_indicator_${TAG}" \
  --output_dir="${VF_INFER_OUT}" \
  --job_name="rt_cup_${GROUP}_vf_${TAG}_infer"

echo "=== [5/5] Training ACP Policy (pi05) from G0 ==="
lerobot-train \
  --dataset.repo_id="local/${MERGED_DATASET}" \
  --dataset.root="./datas/${MERGED_DATASET}" \
  --policy.type=pi05 \
  --policy.pretrained_path="${G0_POLICY_PATH}" \
  --policy.device=cuda \
  --policy.dtype=bfloat16 \
  --policy.gradient_checkpointing=true \
  --batch_size="${POLICY_BATCH_SIZE}" \
  --steps="${POLICY_STEPS}" \
  --save_freq=5000 \
  --acp.enable=true \
  --acp.indicator_field="complementary_info.acp_indicator_${TAG}" \
  --acp.indicator_dropout_prob=0.3 \
  --output_dir="${POLICY_OUT}" \
  --job_name="rt_cup_${GROUP}_pi05_${TAG}" \
  --wandb.enable=true \
  --wandb.mode=offline

echo "=== DONE! Trained checkpoint: ${POLICY_OUT}/checkpoints/last/pretrained_model ==="
