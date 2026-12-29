#!/bin/bash
# Presentation media (12/26): record the two final models with every 2nd step saved (30 fps front + wrist frames).
# Same rollout as the 14 s stacking evaluation (seed 42, 2 envs), but only the first 12 (ACT) / 16 (SmolVLA) episodes,
# which hold the success and failure cases picked for the slides. Frames go to report/rollout_frames/ppt/ (not committed).
cd ~/Desktop/Tung/physical-ai26-course-project
L=logs/ppt_capture.log
log() { echo "$(date '+%F %T') $*" >> $L; }
simenv() { export PATH=$HOME/.local/bin:$(echo "$PATH" | tr : '\n' | grep -v anaconda3 | paste -sd:); unset CONDA_PREFIX PYTHONPATH; source scripts/sim_env.sh >/dev/null 2>&1; export PYTHONUNBUFFERED=1; }
source logs/gpu_guard.sh
P=report/rollout_frames/ppt
log "start"

W=$P/act_slow80k_s42; rm -rf $W
wait_gpu 10000 0 $L
(simenv; CAPTURE_DIR=$W CAPTURE_EVERY=2 python report/stable_test/rollout_watch.py --task=eval/cup_stacking_eval.py \
  --policy_type=lerobot-act --device=cuda --enable_cameras --eval_rounds=12 --num_envs 2 --seed 42 --headless \
  --policy_checkpoint_path=outputs/train/act_cup_slow/checkpoints/080000/pretrained_model > logs/ppt_act_s42.log 2>&1)
log "act done: $(ls $W | wc -l) episode folders"

W=$P/smolvla_S4_s42; rm -rf $W
wait_gpu 10000 0 $L
(simenv; CAPTURE_DIR=$W CAPTURE_EVERY=2 python report/stable_test/rollout_watch.py \
  --task=advanced/eval/cup_stacking_instruct_eval.py --device=cuda --enable_cameras --eval_rounds=16 --num_envs 2 --headless \
  --seed 42 --policy_type=lerobot-smolvla \
  --policy_checkpoint_path=outputs/train/smolvla_S4_dart/checkpoints/030000/pretrained_model > logs/ppt_smolvla_s42.log 2>&1)
log "smolvla done: $(ls $W | wc -l) episode folders"
log "end"
