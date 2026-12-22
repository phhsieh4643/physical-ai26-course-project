#!/bin/bash
# Release-fix pipeline: baseline stable-stack test -> 2nd collector -> stop at 1200 -> merge -> train -> official + stable-stack evals.
cd ~/Desktop/Tung/physical-ai26-course-project
log() { echo "$(date '+%F %T') $*"; }
simenv() { export PATH=$HOME/.local/bin:$(echo "$PATH" | tr : '\n' | grep -v anaconda3 | paste -sd:); unset CONDA_PREFIX PYTHONPATH; source scripts/sim_env.sh >/dev/null 2>&1; export PYTHONUNBUFFERED=1; }
S=/tmp/claude-1000/s/673761246540/scratchpad
OFFICIAL="scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act --device=cuda --enable_cameras --eval_rounds=100 --num_envs 2 --seed 42 --headless"
STABLE="$S/rollout_watch.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act --device=cuda --enable_cameras --eval_rounds=100 --num_envs 2 --seed 42 --headless"
stable() {  # <name> <checkpoint>
  rm -rf report/rollout_frames/stable_$1
  (simenv; CAPTURE_DIR=report/rollout_frames/stable_$1 CAPTURE_EVERY=15 python $STABLE --policy_checkpoint_path=$2 > logs/stable_$1.log 2>&1)
  log "stable $1: $(python3 report/stack_stats.py report/rollout_frames/stable_$1)"
}
official() {  # <name> <checkpoint>
  (simenv; python $OFFICIAL --policy_checkpoint_path=$2 > logs/rollout_$1.log 2>&1)
  log "official $1: $(grep -a Final logs/rollout_$1.log)"
}
cnt() { grep -a "Round done" "$1" 2>/dev/null | grep -o "[0-9]*/[0-9]* envs" | awk -F/ '{s+=$1}END{print s+0}'; }
# h50 (re-plan every 50 steps) on the old final model and the new release-fix model: official + stable, two lanes in parallel.
(official final60k_h50 outputs/train/act_cup_final_h50/pretrained_model; stable final60k_h50 outputs/train/act_cup_final_h50/pretrained_model) &
sleep 120
official rel80k_h50 outputs/train/act_cup_rel_h50/pretrained_model; stable rel80k_h50 outputs/train/act_cup_rel_h50/pretrained_model
wait; log "h50 done"
