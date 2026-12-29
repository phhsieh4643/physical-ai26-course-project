#!/bin/bash
# Demo videos: final model, success termination off, 14 s, frames every 5 steps.
cd ~/Desktop/Tung/physical-ai26-course-project
while pgrep -f "^bash logs/capture2\.sh" >/dev/null; do sleep 20; done
export PATH=$HOME/.local/bin:$(echo "$PATH" | tr : '\n' | grep -v anaconda3 | paste -sd:); unset CONDA_PREFIX PYTHONPATH
source scripts/sim_env.sh >/dev/null 2>&1
export PYTHONUNBUFFERED=1
S=/tmp/claude-1000/s/673761246540/scratchpad
rm -rf report/rollout_frames/watch
CAPTURE_DIR=report/rollout_frames/watch python $S/rollout_watch.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act \
  --policy_checkpoint_path=outputs/train/act_cup_final/checkpoints/060000/pretrained_model --device=cuda --enable_cameras \
  --eval_rounds=4 --num_envs 2 --seed 42 --headless > logs/watch.log 2>&1
for d in report/rollout_frames/watch/ep*; do bash report/make_videos.sh watch $(basename $d); done
echo "$(date) watch done"
