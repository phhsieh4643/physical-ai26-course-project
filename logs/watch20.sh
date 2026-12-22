#!/bin/bash
# Demo videos: final model, success termination off, 14 s, frames every 5 steps.
cd ~/Desktop/Tung/physical-ai26-course-project

export PATH=$HOME/.local/bin:$(echo "$PATH" | tr : '\n' | grep -v anaconda3 | paste -sd:); unset CONDA_PREFIX PYTHONPATH
source scripts/sim_env.sh >/dev/null 2>&1
export PYTHONUNBUFFERED=1
S=/tmp/claude-1000/s/673761246540/scratchpad
rm -rf report/rollout_frames/watch20
CAPTURE_DIR=report/rollout_frames/watch20 python $S/rollout_watch.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act \
  --policy_checkpoint_path=outputs/train/act_cup_final/checkpoints/060000/pretrained_model --device=cuda --enable_cameras \
  --eval_rounds=20 --num_envs 2 --seed 42 --headless > logs/watch20.log 2>&1

echo "$(date) watch20 done"
