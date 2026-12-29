#!/bin/bash
# Advanced task: evaluate the retrained SmolVLA ablations, run beside the S2 (unfrozen) training.
#   S4_dart (cup_instruct + 464 DART episodes, SM_DART_PROB=0.5) 30k/20k, S1_aug 30k; seed 42 official,
#   then S4 30k seed 7 and an S4 30k watch run (failure-mode analysis). Same rollout as smol_abl_eval0.sh.
cd ~/Desktop/Tung/physical-ai26-course-project
L=logs/smol_abl_eval1.log  # same log, resumed
log() { echo "$(date '+%F %T') $*" >> $L; }
simenv() { export PATH=$HOME/.local/bin:$(echo "$PATH" | tr : '\n' | grep -v anaconda3 | paste -sd:); unset CONDA_PREFIX PYTHONPATH; source scripts/sim_env.sh >/dev/null 2>&1; export PYTHONUNBUFFERED=1; }
log "start"
S4=outputs/train/smolvla_S4_dart/checkpoints
S1=outputs/train/smolvla_S1_aug/checkpoints
jlog() { grep -ao "outputs/rollout/[0-9-]*.jsonl" "$1" | tail -1; }
run() {  # <name> <ckpt> <seed> <watch 0/1>
  A="--task=advanced/eval/cup_stacking_instruct_eval.py --device=cuda --enable_cameras --eval_rounds=100 --num_envs 2 --headless --seed $3 --policy_type=lerobot-smolvla --policy_checkpoint_path=$2"
  if [ "$4" = 0 ]; then
    (simenv; python scripts/rollout.py $A > logs/rollout_instruct_$1.log 2>&1)
    log "official $1: $(grep -a Final logs/rollout_instruct_$1.log) $(jlog logs/rollout_instruct_$1.log)"
    log "$(python3 advanced/instruct_stats.py official $(jlog logs/rollout_instruct_$1.log) | tail -1)"
  else
    D=report/rollout_frames/instruct/$1; rm -rf $D
    (simenv; CAPTURE_DIR=$D CAPTURE_EVERY=15 CAPTURE_IMAGES=0 python report/stable_test/rollout_watch.py $A > logs/watch_instruct_$1.log 2>&1)
    log "watch $1: $(jlog logs/watch_instruct_$1.log)"
    log "$(python3 advanced/instruct_stats.py watch $D $(jlog logs/watch_instruct_$1.log) | tail -1)"
  fi
}
# S4_30k_s42 done 12/22 08:45 (84%); S1_30k_s42 dropped (S1 stopped at 66 eps, 7/66). Resumed 12/22 beside another user's GPU job: one rollout at a time.
run S4_30k_s7  $S4/030000/pretrained_model 7 0
run S4_20k_s42 $S4/020000/pretrained_model 42 0
run S4_30k_watch_s42 $S4/030000/pretrained_model 42 1
log "all done"
