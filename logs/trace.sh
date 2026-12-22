#!/bin/bash
# Per-step trace of the release (new model + h50), 20 episodes, 20 s each, to see how the cup topples.
cd ~/Desktop/Tung/physical-ai26-course-project
while pgrep -f "^bash logs/seed7_eval\.sh" >/dev/null; do sleep 30; done
export PATH=$HOME/.local/bin:$(echo "$PATH" | tr : '\n' | grep -v anaconda3 | paste -sd:); unset CONDA_PREFIX PYTHONPATH
source scripts/sim_env.sh >/dev/null 2>&1; export PYTHONUNBUFFERED=1
S=/tmp/claude-1000/s/673761246540/scratchpad
rm -rf report/rollout_frames/trace_rel
CAPTURE_DIR=report/rollout_frames/trace_rel CAPTURE_EVERY=15 WATCH_SECONDS=20 python $S/rollout_trace.py --task=eval/cup_stacking_eval.py \
  --policy_type=lerobot-act --policy_checkpoint_path=outputs/train/act_cup_rel_h50/pretrained_model --device=cuda --enable_cameras \
  --eval_rounds=20 --num_envs 2 --seed 42 --headless > logs/trace_rel.log 2>&1
echo "$(date) trace done"
