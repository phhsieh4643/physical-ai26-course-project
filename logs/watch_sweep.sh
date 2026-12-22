#!/bin/bash
# Stable-stack test (success termination off, 14 s) for inference variants of the final 60k model.
cd ~/Desktop/Tung/physical-ai26-course-project
export PATH=$HOME/.local/bin:$(echo "$PATH" | tr : '\n' | grep -v anaconda3 | paste -sd:); unset CONDA_PREFIX PYTHONPATH
source scripts/sim_env.sh >/dev/null 2>&1
export PYTHONUNBUFFERED=1
S=/tmp/claude-1000/s/673761246540/scratchpad
for v in te h50 h25; do
  rm -rf report/rollout_frames/watch_$v
  CAPTURE_DIR=report/rollout_frames/watch_$v CAPTURE_EVERY=15 python $S/rollout_watch.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act \
    --policy_checkpoint_path=outputs/train/act_cup_final_$v/pretrained_model --device=cuda --enable_cameras \
    --eval_rounds=20 --num_envs 2 --seed 42 --headless > logs/watch_$v.log 2>&1
  echo "$(date) $v done"
done
