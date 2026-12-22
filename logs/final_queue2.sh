#!/bin/bash
# Capture final-model frames and evaluate the 120k checkpoint (two sims in parallel, no training running).
cd ~/Desktop/Tung/physical-ai26-course-project
export PATH=$HOME/.local/bin:$(echo "$PATH" | tr : '\n' | grep -v anaconda3 | paste -sd:); unset CONDA_PREFIX PYTHONPATH
source scripts/sim_env.sh >/dev/null 2>&1
export PYTHONUNBUFFERED=1
S=/tmp/claude-1000/s/673761246540/scratchpad
C=outputs/train/act_cup_final/checkpoints
CAPTURE_DIR=report/rollout_frames/final python $S/rollout_capture.py --task=eval/cup_stacking_eval.py \
  --policy_type=lerobot-act --policy_checkpoint_path=$C/060000/pretrained_model \
  --device=cuda --enable_cameras --eval_rounds=8 --num_envs 2 --seed 42 --headless > logs/capture_final.log 2>&1 &
sleep 90
python scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act --device=cuda --enable_cameras \
  --eval_rounds=100 --num_envs 2 --seed 42 --headless --policy_checkpoint_path=$C/last/pretrained_model > logs/rollout_final.log 2>&1
echo "$(date) last: $(grep -a Final logs/rollout_final.log)"
wait
L=$(ls -t outputs/rollout/*.jsonl | head -1)
uv run python scripts/store.py compare --store stores/cup_final --spec my_specs/object_pose.ttl my_specs/image_augmentation.ttl --rollout-log $L --format text > logs/compare_final.log 2>&1
echo "$(date) compare done ($L)"
