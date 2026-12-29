#!/bin/bash
# Simulator lane: run simulator jobs one after another, so the GPU (24 GB) holds at most
# one training run plus one Isaac Sim process (three processes peaked above 24 GB).
cd "$(dirname "$0")/.."
export PATH=$HOME/.local/bin:$(echo "$PATH" | tr : '\n' | grep -v anaconda3 | paste -sd:)
unset CONDA_PREFIX PYTHONPATH
source scripts/sim_env.sh >/dev/null 2>&1
S=/tmp/claude-1000/s/673761246540/scratchpad
log() { echo "$(date '+%F %T') $*"; }

# 1. wait for the running v2 evaluation
while pgrep -f "^python scripts/rollout.py.*act_cup_v2/" >/dev/null; do sleep 30; done
log "v2 eval finished"

# 2. placement-gate test of the state machine in the far-left corner
log "diag_place start"
(cd $S && DIAG_SEED=5 PYTHONUNBUFFERED=1 timeout -s KILL 2400 python diag_place.py --place_gate 0.008 \
  --num_envs 2 --rounds 3 --blue_x -0.10 -0.05 --blue_y -0.05 0.05 --device cuda --enable_cameras --headless \
  > diag_place_gate.log 2>&1)
log "diag_place done: $(grep -a 'success \[' $S/diag_place_gate.log | tr '\n' ' ')"

# 3. v3 evaluation once v3 training has written its last checkpoint
while pgrep -f "lerobot-train --dataset.repo_id=tung/cup_v3" >/dev/null \
      || [ ! -e outputs/train/act_cup_v3/checkpoints/last/pretrained_model/model.safetensors ]; do sleep 60; done
log "v3 eval start"
PYTHONUNBUFFERED=1 python scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act \
  --policy_checkpoint_path=outputs/train/act_cup_v3/checkpoints/last/pretrained_model --device=cuda \
  --enable_cameras --eval_rounds=100 --num_envs 2 --seed 42 --headless > logs/rollout_v3.log 2>&1
log "v3 eval done: $(grep -a 'Final success rate' logs/rollout_v3.log)"
