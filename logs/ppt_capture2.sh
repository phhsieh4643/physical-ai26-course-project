#!/bin/bash
# Presentation media, second batch (12/26): the "before" models that the slides compare against the final ones.
# Same 14 s rollout as the stacking evaluation (seed 42, 2 envs), every 2nd step saved (30 fps front + wrist frames).
#   act_cup_v1 (baseline, official success 2%), act_cup_rel2 80k (cup-center alignment: stacks, then often falls),
#   act_instruct 80k (ACT on the instructed task: ignores the text), smolvla_instruct 30k (SmolVLA baseline S0).
# act_instruct: images only for the 25 pink-on-blue episodes among the first 50 (CAPTURE_EPS), where the earlier
# seed-42 run stacked in the wrong direction (ep 22, 37, 40, 48). Frames go to report/rollout_frames/ppt/ (not committed).
cd ~/Desktop/Tung/physical-ai26-course-project
L=logs/ppt_capture.log
log() { echo "$(date '+%F %T') $*" >> $L; }
simenv() { export PATH=$HOME/.local/bin:$(echo "$PATH" | tr : '\n' | grep -v anaconda3 | paste -sd:); unset CONDA_PREFIX PYTHONPATH; source scripts/sim_env.sh >/dev/null 2>&1; export PYTHONUNBUFFERED=1; }
source logs/gpu_guard.sh
P=report/rollout_frames/ppt
ENTRY="--task=eval/cup_stacking_eval.py --policy_type=lerobot-act --device=cuda --enable_cameras --num_envs 2 --seed 42 --headless"
ADV="--task=advanced/eval/cup_stacking_instruct_eval.py --device=cuda --enable_cameras --num_envs 2 --seed 42 --headless"
log "batch 2 start"

W=$P/act_v1_s42; rm -rf $W; wait_gpu 10000 0 $L
(simenv; CAPTURE_DIR=$W CAPTURE_EVERY=2 python report/stable_test/rollout_watch.py $ENTRY --eval_rounds=8 \
  --policy_checkpoint_path=outputs/train/act_cup_v1/checkpoints/last/pretrained_model > logs/ppt_act_v1_s42.log 2>&1)
log "act_v1 done: $(ls $W | wc -l) episode folders"

W=$P/act_rel2_80k_s42; rm -rf $W; wait_gpu 10000 0 $L
(simenv; CAPTURE_DIR=$W CAPTURE_EVERY=2 python report/stable_test/rollout_watch.py $ENTRY --eval_rounds=10 \
  --policy_checkpoint_path=outputs/train/act_cup_rel2/checkpoints/080000/pretrained_model > logs/ppt_act_rel2_s42.log 2>&1)
log "act_rel2 done: $(ls $W | wc -l) episode folders"

W=$P/act_instruct_s42; rm -rf $W; wait_gpu 10000 0 $L
(simenv; CAPTURE_DIR=$W CAPTURE_EVERY=2 CAPTURE_EPS=1,4,5,6,9,11,14,20,21,22,24,25,27,30,33,35,37,38,40,41,42,43,47,48,49 \
  python report/stable_test/rollout_watch.py $ADV --eval_rounds=50 --policy_type=lerobot-act \
  --policy_checkpoint_path=outputs/train/act_instruct/checkpoints/080000/pretrained_model > logs/ppt_act_instruct_s42.log 2>&1)
log "act_instruct done: $(ls $W | wc -l) episode folders"

W=$P/smolvla_S0_s42; rm -rf $W; wait_gpu 10000 0 $L
(simenv; CAPTURE_DIR=$W CAPTURE_EVERY=2 python report/stable_test/rollout_watch.py $ADV --eval_rounds=10 --policy_type=lerobot-smolvla \
  --policy_checkpoint_path=outputs/train/smolvla_instruct/checkpoints/030000/pretrained_model > logs/ppt_smolvla_S0_s42.log 2>&1)
log "smolvla_S0 done: $(ls $W | wc -l) episode folders"
log "batch 2 end"
