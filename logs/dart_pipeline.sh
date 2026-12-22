#!/bin/bash
# Advanced task, improvement S4_dart: recovery demos (SM_DART_PROB=0.5, see CupStackingInstructStateMachine).
# Why: SmolVLA fits the clean demos well offline (mean joint error 0.0029 rad) but in closed loop comes down
# 2-5 cm off the cup and grasps air (77/100 never lift); the clean demos never show an off hand correcting.
# Steps: wait for S1 training (pid $1) -> 2 collectors x 320 attempts -> merge with cup_instruct ->
# train S4_dart (same settings as S0: batch 32, 30k, AMP) -> then the postponed S2/S3 (smol_abl_train2.sh).
cd ~/Desktop/Tung/physical-ai26-course-project
L=logs/dart_pipeline.log
log() { echo "$(date '+%F %T') $*" >> $L; }
while kill -0 $1 2>/dev/null; do sleep 60; done
log "start"
(
  export PATH=$HOME/.local/bin:$(echo "$PATH" | tr : '\n' | grep -v anaconda3 | paste -sd:); unset CONDA_PREFIX PYTHONPATH
  source scripts/sim_env.sh >/dev/null 2>&1
  for k in a b; do
    seed=$((400 + $(printf '%d' "'$k") - 96))
    rm -rf datasets/tung/cup_dart_$k
    SM_DART_PROB=0.5 python scripts/datagen/generate.py --task HCIS-CupStacking-Instruct-v0 --num_demos 320 --num_envs 4 --seed $seed \
      --device cuda --enable_cameras --headless --record --use_lerobot_recorder \
      --lerobot_dataset_repo_id tung/cup_dart_$k > logs/collect_cup_dart_$k.log 2>&1 &
    sleep 90
  done
  wait
)
for k in a b; do log "cup_dart_$k: $(grep -ac 'success\.' logs/collect_cup_dart_$k.log) saved / $(grep -ac 'Data Usage' logs/collect_cup_dart_$k.log) tries"; done
rm -rf datasets/tung/cup_instruct_dart
HF_LEROBOT_HOME=$PWD/datasets .venv/bin/python - >> $L 2>&1 <<'PY'
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.dataset_tools import merge_datasets
ds = [LeRobotDataset(f"tung/{n}", root=f"datasets/tung/{n}", video_backend="pyav") for n in ("cup_instruct", "cup_dart_a", "cup_dart_b")]
m = merge_datasets(ds, output_repo_id="tung/cup_instruct_dart", output_dir="datasets/tung/cup_instruct_dart")
print("merged", m.meta.total_episodes, m.meta.total_frames)
PY
log "$(tail -1 $L)"
.venv/bin/lerobot-train --dataset.repo_id=tung/cup_instruct_dart --dataset.root=datasets/tung/cup_instruct_dart --dataset.video_backend=pyav \
  --policy.type=smolvla --policy.pretrained_path=lerobot/smolvla_base --policy.device=cuda --policy.use_amp=true \
  --batch_size=32 --steps=30000 --save_freq=10000 --log_freq=200 --seed=1000 --num_workers=8 --wandb.enable=false --policy.push_to_hub=false \
  --output_dir=outputs/train/smolvla_S4_dart --job_name=smolvla_S4_dart > logs/train_smolvla_S4_dart.log 2>&1
log "S4_dart exit $?: $(ls outputs/train/smolvla_S4_dart/checkpoints 2>/dev/null | tr '\n' ' ')"
bash logs/smol_abl_train2.sh 1
log "pipeline done"
