#!/usr/bin/env bash
# 5-Fold Stratified Cross-Fitting + s15 (15-frame moving median) + p40 (positive_ratio=0.4)
# Runs cleanly on a single 48GB GPU without modifying any existing source files under src/.
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export HF_DATASETS_CACHE="$PWD/.cache/huggingface/datasets"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export ACCELERATE_MIXED_PRECISION=bf16

DATASET_REPO="${DATASET_REPO:-local/kettle_demo100androllout80_180}"
DATASET_ROOT="${DATASET_ROOT:-./datas/kettle_demo100androllout80_180}"
WORK_ROOT="${WORK_ROOT:-outputs/value_crossfit/kettle_r1_180_5fold}"
SPLITS_JSON="${WORK_ROOT}/splits.json"

NUM_FOLDS="${NUM_FOLDS:-5}"
DEMO_COUNT="${DEMO_COUNT:-100}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-32}"
TRAIN_STEPS="${TRAIN_STEPS:-6000}"
SAVE_FREQ="${SAVE_FREQ:-2000}"
INFER_BATCH_SIZE="${INFER_BATCH_SIZE:-64}"
NUM_WORKERS="${NUM_WORKERS:-4}"

# Default post-processing recipe: n_step=30 + s15 (0.5s @ 30fps) + p40 (positive_ratio=0.4)
N_STEP="${N_STEP:-30}"
SMOOTH_WINDOW="${SMOOTH_WINDOW:-15}"
POSITIVE_RATIO="${POSITIVE_RATIO:-0.4}"

# Raw stitched OOF columns written incrementally by per-fold lerobot-value-infer
RAW_VALUE_FIELD="${RAW_VALUE_FIELD:-complementary_info.value_r1_cf5}"
RAW_ADV_FIELD="${RAW_ADV_FIELD:-complementary_info.advantage_r1_cf5}"
RAW_IND_FIELD="${RAW_IND_FIELD:-complementary_info.acp_indicator_r1_cf5}"

# Final s15 + p40 columns written globally across all episodes (used directly by lerobot-train)
VALUE_FIELD="${VALUE_FIELD:-complementary_info.value_r1_cf5_s15_p40}"
ADV_FIELD="${ADV_FIELD:-complementary_info.advantage_r1_cf5_s15_p40}"
IND_FIELD="${IND_FIELD:-complementary_info.acp_indicator_r1_cf5_s15_p40}"

VIZ_EPISODES="${VIZ_EPISODES:-0,1,100,105,110,120}"
VIZ_DIR="${VIZ_DIR:-${WORK_ROOT}/viz_s15_p40}"

mkdir -p "${WORK_ROOT}"

# 0. One-time lightweight backup of parquet + metadata (~100 MB, excludes videos)
if [[ ! -d "${WORK_ROOT}/backup_parquet_meta" ]]; then
  echo "[Backup] Backing up parquet data and meta/info.json to ${WORK_ROOT}/backup_parquet_meta ..."
  mkdir -p "${WORK_ROOT}/backup_parquet_meta"
  cp -a "${DATASET_ROOT}/data" "${WORK_ROOT}/backup_parquet_meta/data"
  cp -a "${DATASET_ROOT}/meta" "${WORK_ROOT}/backup_parquet_meta/meta"
fi

# 1. Generate stratified 5-fold episode splits
if [[ ! -f "${SPLITS_JSON}" ]]; then
  python scripts/prepare_5fold_value_splits.py \
    --dataset-root "${DATASET_ROOT}" \
    --num-folds "${NUM_FOLDS}" \
    --demo-count "${DEMO_COUNT}" \
    --seed 1000 \
    --output-json "${SPLITS_JSON}"
else
  echo "[Splits] Reusing existing ${SPLITS_JSON}"
fi

# 2. Train each fold on 80% episodes and infer ONLY on its held-out 20% episodes
FINAL_STEP_STR=$(printf "%06d" "${TRAIN_STEPS}")
for ((fold=0; fold<NUM_FOLDS; fold++)); do
  FOLD_TRAIN_DIR="${WORK_ROOT}/train_fold_${fold}"
  FOLD_INFER_DIR="${WORK_ROOT}/infer_fold_${fold}"
  FINAL_MODEL_DIR="${FOLD_TRAIN_DIR}/checkpoints/${FINAL_STEP_STR}/pretrained_model"
  LAST_CFG_PATH="${FOLD_TRAIN_DIR}/checkpoints/last/pretrained_model/value_train_config.json"
  INFER_DONE_FLAG="${FOLD_INFER_DIR}/infer_done.flag"

  TRAIN_EPS=$(python -c "import json; d=json.load(open('${SPLITS_JSON}')); print(json.dumps(d['folds'][${fold}]['train_episodes']))")
  VAL_EPS=$(python -c "import json; d=json.load(open('${SPLITS_JSON}')); print(json.dumps(d['folds'][${fold}]['val_episodes']))")
  N_TRAIN_EPS=$(python -c "import json; d=json.load(open('${SPLITS_JSON}')); print(d['folds'][${fold}]['num_train_episodes'])")
  N_VAL_EPS=$(python -c "import json; d=json.load(open('${SPLITS_JSON}')); print(d['folds'][${fold}]['num_val_episodes'])")

  if [[ ! -f "${FINAL_MODEL_DIR}/model.safetensors" ]]; then
    echo "========================================================================"
    echo "[Fold ${fold}/${NUM_FOLDS}] Training value model on ${N_TRAIN_EPS} episodes (steps=${TRAIN_STEPS}, bs=${TRAIN_BATCH_SIZE}) ..."
    echo "========================================================================"
    if [[ -f "${LAST_CFG_PATH}" ]]; then
      echo "[Fold ${fold}/${NUM_FOLDS}] Resuming interrupted fold from ${LAST_CFG_PATH} ..."
      python scripts/resume_value_train.py \
        --resume=true \
        --config_path="${LAST_CFG_PATH}" \
        --wandb.enable=false
    else
      if [[ -d "${FOLD_TRAIN_DIR}" ]]; then
        rm -rf "${FOLD_TRAIN_DIR}"
      fi
      lerobot-value-train \
        --dataset.repo_id="${DATASET_REPO}" \
        --dataset.root="${DATASET_ROOT}" \
        --dataset.episodes="${TRAIN_EPS}" \
        --dataset.video_backend=pyav \
        --dataset.image_transforms.enable=false \
        --value.type=pistar06 \
        --value.camera_features='["observation.images.head", "observation.images.wrist"]' \
        --value.state_feature=observation.state \
        --value.device=cuda \
        --value.dtype=bfloat16 \
        --value.use_gradient_checkpointing=true \
        --value.optimizer_lr=3e-5 \
        --value.scheduler_warmup_steps=200 \
        --value.scheduler_decay_steps="${TRAIN_STEPS}" \
        --value.scheduler_decay_lr=1e-6 \
        --value.push_to_hub=false \
        --value.vision_repo_id="$PWD/pretrained/siglip-so400m-patch14-384" \
        --value.language_repo_id="$PWD/pretrained/gemma-3-270m" \
        --targets.success_field=episode_success \
        --batch_size="${TRAIN_BATCH_SIZE}" \
        --num_workers="${NUM_WORKERS}" \
        --steps="${TRAIN_STEPS}" \
        --log_freq=100 \
        --save_freq="${SAVE_FREQ}" \
        --seed=1000 \
        --job_name="vf_fold${fold}" \
        --output_dir="${FOLD_TRAIN_DIR}" \
        --resume=false \
        --wandb.enable=true \
        --wandb.mode=offline \
        --wandb.disable_artifact=true
    fi
  else
    echo "[Fold ${fold}/${NUM_FOLDS}] Found completed checkpoint at ${FINAL_MODEL_DIR}, skipping training."
  fi

  if [[ ! -f "${INFER_DONE_FLAG}" ]]; then
    echo "========================================================================"
    echo "[Fold ${fold}/${NUM_FOLDS}] Running out-of-fold value_infer on ${N_VAL_EPS} held-out episodes ..."
    echo "========================================================================"
    lerobot-value-infer \
      --dataset.repo_id="${DATASET_REPO}" \
      --dataset.root="${DATASET_ROOT}" \
      --dataset.episodes="${VAL_EPS}" \
      --dataset.success_field=episode_success \
      --inference.checkpoint_path="${FINAL_MODEL_DIR}" \
      --runtime.device=cuda \
      --runtime.batch_size="${INFER_BATCH_SIZE}" \
      --runtime.num_workers="${NUM_WORKERS}" \
      --acp.enable=true \
      --acp.n_step="${N_STEP}" \
      --acp.positive_ratio="${POSITIVE_RATIO}" \
      --acp.value_field="${RAW_VALUE_FIELD}" \
      --acp.advantage_field="${RAW_ADV_FIELD}" \
      --acp.indicator_field="${RAW_IND_FIELD}" \
      --output_dir="${FOLD_INFER_DIR}" \
      --job_name="vf_fold${fold}.infer"
    touch "${INFER_DONE_FLAG}"
  else
    echo "[Fold ${fold}/${NUM_FOLDS}] Found ${INFER_DONE_FLAG}, skipping inference."
  fi
done

# 3. Compute global s15 + p40 (smooth_window=15, n_step=30, positive_ratio=0.4) across all frames
echo "========================================================================"
echo "[Finalize] Computing global s${SMOOTH_WINDOW} + p$(python -c "print(int(round(${POSITIVE_RATIO}*100)))") (n_step=${N_STEP}) ACP annotations ..."
echo "========================================================================"
python scripts/finalize_5fold_value_acp.py \
  --repo-id "${DATASET_REPO}" \
  --dataset-root "${DATASET_ROOT}" \
  --raw-value-field "${RAW_VALUE_FIELD}" \
  --value-field "${VALUE_FIELD}" \
  --advantage-field "${ADV_FIELD}" \
  --indicator-field "${IND_FIELD}" \
  --smooth-window "${SMOOTH_WINDOW}" \
  --n-step "${N_STEP}" \
  --positive-ratio "${POSITIVE_RATIO}"

# 4. Export visualization plots & videos for the final s15 + p40 annotations
python scripts/viz_value_infer.py \
  --dataset-dir "${DATASET_ROOT}" \
  --episodes "${VIZ_EPISODES}" \
  --value-field "${VALUE_FIELD}" \
  --advantage-field "${ADV_FIELD}" \
  --indicator-field "${IND_FIELD}" \
  --output-dir "${VIZ_DIR}"

echo "[Done] 5-fold cross-fitting + s${SMOOTH_WINDOW} + p40 complete!"
echo "       ACP indicator column ready for lerobot-train: ${IND_FIELD}"
echo "       Visualizations saved to: ${VIZ_DIR}"
