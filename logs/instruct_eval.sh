#!/bin/bash
# Advanced task evaluation: ACT baseline (80k) vs SmolVLA (30k) on advanced/eval/cup_stacking_instruct_eval.py.
# Lane 1: official runs (success termination, 20 s). Lane 2: watch runs (no success termination, 14 s, rel.txt per episode).
# Seeds 42 and 7, 100 episodes each. Per-direction stats with advanced/instruct_stats.py.
cd ~/Desktop/Tung/physical-ai26-course-project
L=logs/instruct_eval.log
log() { echo "$(date '+%F %T') $*" >> $L; }
simenv() { export PATH=$HOME/.local/bin:$(echo "$PATH" | tr : '\n' | grep -v anaconda3 | paste -sd:); unset CONDA_PREFIX PYTHONPATH; source scripts/sim_env.sh >/dev/null 2>&1; export PYTHONUNBUFFERED=1; }
ACT=outputs/train/act_instruct/checkpoints/080000/pretrained_model
SMOL=outputs/train/smolvla_instruct/checkpoints/030000/pretrained_model
ARGS="--task=advanced/eval/cup_stacking_instruct_eval.py --device=cuda --enable_cameras --eval_rounds=100 --num_envs 2 --headless"
jlog() { grep -ao "outputs/rollout/[0-9-]*.jsonl" "$1" | tail -1; }
official() {  # <name> <type> <ckpt> <seed>
  (simenv; python scripts/rollout.py $ARGS --policy_type=lerobot-$2 --seed $4 --policy_checkpoint_path=$3 > logs/rollout_instruct_$1.log 2>&1)
  log "official $1: $(grep -a Final logs/rollout_instruct_$1.log) $(jlog logs/rollout_instruct_$1.log)"
  log "$(python3 advanced/instruct_stats.py official $(jlog logs/rollout_instruct_$1.log) | tail -1)"
}
watch() {  # <name> <type> <ckpt> <seed> <images 0/1>
  D=report/rollout_frames/instruct/$1; rm -rf $D
  (simenv; CAPTURE_DIR=$D CAPTURE_EVERY=15 CAPTURE_IMAGES=$5 python report/stable_test/rollout_watch.py $ARGS --policy_type=lerobot-$2 \
     --seed $4 --policy_checkpoint_path=$3 > logs/watch_instruct_$1.log 2>&1)
  log "watch $1: $(jlog logs/watch_instruct_$1.log)"
  log "$(python3 advanced/instruct_stats.py watch $D $(jlog logs/watch_instruct_$1.log) | tail -1)"
}
log "start"
(official smol_s42 smolvla $SMOL 42; official act_s42 act $ACT 42; official smol_s7 smolvla $SMOL 7; official act_s7 act $ACT 7) &
sleep 120
watch smol_s42 smolvla $SMOL 42 1; watch act_s42 act $ACT 42 1; watch smol_s7 smolvla $SMOL 7 0; watch act_s7 act $ACT 7 0
wait
log "all done"
