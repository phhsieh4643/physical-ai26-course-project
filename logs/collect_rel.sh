#!/bin/bash
# Re-collect with the open-in-place release phase. Usage: collect_rel.sh <seed> <name>
cd ~/Desktop/Tung/physical-ai26-course-project
export PATH=$HOME/.local/bin:$(echo "$PATH" | tr : '\n' | grep -v anaconda3 | paste -sd:); unset CONDA_PREFIX PYTHONPATH
source scripts/sim_env.sh >/dev/null 2>&1
exec python scripts/datagen/generate.py --task HCIS-CupStacking-SingleArm-Wide-v0 --num_demos 900 --num_envs 4 --seed $1 \
  --device cuda --enable_cameras --headless --record --use_lerobot_recorder --lerobot_dataset_repo_id tung/$2 > logs/collect_$2.log 2>&1
