#!/bin/bash
# Evaluate the final model: 60k checkpoint while training continues, then the last checkpoint.
cd ~/Desktop/Tung/physical-ai26-course-project
export PATH=$HOME/.local/bin:$(echo "$PATH" | tr : '\n' | grep -v anaconda3 | paste -sd:); unset CONDA_PREFIX PYTHONPATH
source scripts/sim_env.sh
export PYTHONUNBUFFERED=1
R="python scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act --device=cuda --enable_cameras --eval_rounds=100 --num_envs 2 --seed 42 --headless"
C=outputs/train/act_cup_final/checkpoints
until [ -f $C/060000/pretrained_model/model.safetensors ]; do sleep 60; done; sleep 60
$R --policy_checkpoint_path=$C/060000/pretrained_model > logs/rollout_final_60k.log 2>&1
echo "$(date) 60k: $(grep -a Final logs/rollout_final_60k.log)"
while pgrep -f "lerobot-train.*act_cup_final" >/dev/null; do sleep 60; done
$R --policy_checkpoint_path=$C/last/pretrained_model > logs/rollout_final.log 2>&1
echo "$(date) last: $(grep -a Final logs/rollout_final.log)"
L=$(ls -t outputs/rollout/*.jsonl | head -1)
uv run python scripts/store.py compare --store stores/cup_final --spec my_specs/object_pose.ttl my_specs/image_augmentation.ttl --rollout-log $L --format text > logs/compare_final.log 2>&1
echo "$(date) compare done ($L)"
