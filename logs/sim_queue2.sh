#!/bin/bash
# Simulator lane, part 2 (one Isaac Sim process at a time next to one training run).
cd "$(dirname "$0")/.."
export PATH=$HOME/.local/bin:$(echo "$PATH" | tr : '\n' | grep -v anaconda3 | paste -sd:)
unset CONDA_PREFIX PYTHONPATH
source scripts/sim_env.sh >/dev/null 2>&1
S=/tmp/claude-1000/s/673761246540/scratchpad
log() { echo "$(date '+%F %T') $*"; }

while pgrep -f "logs/sim_queue\.sh" >/dev/null; do sleep 60; done
log "part 1 finished"

# 1. Rollout screenshots for the report (episodes 0-7 of the seed-42 evaluation).
for v in v2 v1; do
  log "capture $v"
  CAPTURE_DIR=report/rollout_frames/$v PYTHONUNBUFFERED=1 python $S/rollout_capture.py --task=eval/cup_stacking_eval.py \
    --policy_type=lerobot-act --policy_checkpoint_path=outputs/train/act_cup_$v/checkpoints/last/pretrained_model \
    --device=cuda --enable_cameras --eval_rounds=8 --num_envs 2 --seed 42 --headless > logs/capture_$v.log 2>&1
done

# 2. State-machine A/B over the whole wide range, same seed: without / with the placement gate.
for g in 0 0.008; do
  log "sm test gate=$g"
  (cd $S && DIAG_SEED=7 PYTHONUNBUFFERED=1 timeout -s KILL 5400 python diag_place.py --place_gate $g --num_envs 4 \
    --rounds 3 --blue_x -0.10 0.10 --blue_y -0.10 0.10 --device cuda --enable_cameras --headless > sm_ab_gate$g.log 2>&1)
  log "sm test gate=$g: $(grep -a 'success \[' $S/sm_ab_gate$g.log | tr '\n' ' ')"
done
