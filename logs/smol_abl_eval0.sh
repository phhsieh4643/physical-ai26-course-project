#!/bin/bash
# Advanced task, inference-only ablations (no retraining), run beside the SmolVLA ablation training:
#   S0 (smolvla_instruct 30k) with action horizon 25 and 10 (basic task: h50 beat h100 by a lot),
#   S0 checkpoints 10k and 20k (basic task: 60k beat 120k), ACT baseline with horizon 50.
# Seed 42, 100 episodes, official + watch each. Waits for the running evaluation pipeline (pid $1).
# 12/21 22:15: h25 official done (22%); restarted with SKIP_DONE=1 and WATCH=0 (official only, eval was 2 h/100 episodes).
cd ~/Desktop/Tung/physical-ai26-course-project
L=logs/smol_abl_eval0.log
log() { echo "$(date '+%F %T') $*" >> $L; }
simenv() { export PATH=$HOME/.local/bin:$(echo "$PATH" | tr : '\n' | grep -v anaconda3 | paste -sd:); unset CONDA_PREFIX PYTHONPATH; source scripts/sim_env.sh >/dev/null 2>&1; export PYTHONUNBUFFERED=1; }
while kill -0 $1 2>/dev/null; do sleep 60; done
[ "$SKIP_DONE" = 1 ] || sleep 300  # let the ablation training start first
log "start"
C=outputs/train/smolvla_instruct/checkpoints
ACT=outputs/train/act_instruct/checkpoints/080000/pretrained_model
ARGS="--task=advanced/eval/cup_stacking_instruct_eval.py --device=cuda --enable_cameras --eval_rounds=100 --num_envs 2 --headless --seed 42"
jlog() { grep -ao "outputs/rollout/[0-9-]*.jsonl" "$1" | tail -1; }
run() {  # <name> <type> <ckpt> <extra args>
  (simenv; python scripts/rollout.py $ARGS --policy_type=lerobot-$2 --policy_checkpoint_path=$3 $4 > logs/rollout_instruct_$1.log 2>&1)
  log "official $1: $(grep -a Final logs/rollout_instruct_$1.log) $(jlog logs/rollout_instruct_$1.log)"
  log "$(python3 advanced/instruct_stats.py official $(jlog logs/rollout_instruct_$1.log) | tail -1)"
  [ "$WATCH" = 0 ] && return
  D=report/rollout_frames/instruct/$1; rm -rf $D
  (simenv; CAPTURE_DIR=$D CAPTURE_EVERY=15 CAPTURE_IMAGES=0 python report/stable_test/rollout_watch.py $ARGS --policy_type=lerobot-$2 \
     --policy_checkpoint_path=$3 $4 > logs/watch_instruct_$1.log 2>&1)
  log "watch $1: $(jlog logs/watch_instruct_$1.log)"
  log "$(python3 advanced/instruct_stats.py watch $D $(jlog logs/watch_instruct_$1.log) | tail -1)"
}
[ "$SKIP_DONE" = 1 ] || run smol_h25_s42 smolvla $C/030000/pretrained_model "--policy_action_horizon 25"
run smol_h10_s42 smolvla $C/030000/pretrained_model "--policy_action_horizon 10"
run smol10k_s42 smolvla $C/010000/pretrained_model ""
run smol20k_s42 smolvla $C/020000/pretrained_model ""
run act_h50_s42 act $ACT "--policy_action_horizon 50"
log "all done"
