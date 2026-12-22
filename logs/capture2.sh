#!/bin/bash
# Re-capture rollouts: frames every 5 steps (12 fps), stop at each episode's real end (end.txt).
cd ~/Desktop/Tung/physical-ai26-course-project
export PATH=$HOME/.local/bin:$(echo "$PATH" | tr : '\n' | grep -v anaconda3 | paste -sd:); unset CONDA_PREFIX PYTHONPATH
source scripts/sim_env.sh >/dev/null 2>&1
export PYTHONUNBUFFERED=1
S=/tmp/claude-1000/s/673761246540/scratchpad
for v in final:act_cup_final/checkpoints/060000 v2:act_cup_v2/checkpoints/last v1:act_cup_v1/checkpoints/last; do
  n=${v%%:*}; c=outputs/train/${v#*:}/pretrained_model
  CAPTURE_DIR=report/rollout_frames/$n python $S/rollout_capture.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act \
    --policy_checkpoint_path=$c --device=cuda --enable_cameras --eval_rounds=8 --num_envs 2 --seed 42 --headless > logs/capture2_$n.log 2>&1
  echo "$(date) $n: $(grep -a Final logs/capture2_$n.log)"
done
