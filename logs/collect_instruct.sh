#!/bin/bash
# Advanced task data: 3 collectors in parallel, 320 attempts each (seeds 201-203), then merge into tung/cup_instruct.
cd ~/Desktop/Tung/physical-ai26-course-project
export PATH=$HOME/.local/bin:$(echo "$PATH" | tr : '\n' | grep -v anaconda3 | paste -sd:); unset CONDA_PREFIX PYTHONPATH
source scripts/sim_env.sh
L=logs/collect_instruct.log
for k in a b c; do
  seed=$((200 + $(printf '%d' "'$k") - 96))
  python scripts/datagen/generate.py --task HCIS-CupStacking-Instruct-v0 --num_demos 320 --num_envs 4 --seed $seed \
    --device cuda --enable_cameras --headless --record --use_lerobot_recorder \
    --lerobot_dataset_repo_id tung/cup_instruct_$k > logs/collect_cup_instruct_$k.log 2>&1 &
  echo "$(date '+%F %T') started cup_instruct_$k seed $seed" >> $L
  sleep 90
done
wait
for k in a b c; do echo "$(date '+%F %T') cup_instruct_$k: $(grep -ac 'success\.' logs/collect_cup_instruct_$k.log) saved / $(grep -ac 'Data Usage' logs/collect_cup_instruct_$k.log) tries" >> $L; done
HF_LEROBOT_HOME=$PWD/datasets .venv/bin/python - >> $L 2>&1 <<'PY'
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.dataset_tools import merge_datasets
ds = [LeRobotDataset(f"tung/cup_instruct_{k}", root=f"datasets/tung/cup_instruct_{k}", video_backend="pyav") for k in "abc"]
m = merge_datasets(ds, output_repo_id="tung/cup_instruct", output_dir="datasets/tung/cup_instruct")
print("merged", m.meta.total_episodes, m.meta.total_frames)
PY
echo "$(date '+%F %T') done" >> $L
