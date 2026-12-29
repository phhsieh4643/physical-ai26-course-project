#!/bin/bash
# Multi-seed evaluation: N workers (default 3 simulators) take jobs from logs/seeds/queue.txt.
# Results: logs/seeds/results.tsv (<test> <name> <seed> <success %>). A failed job is retried once.
cd ~/Desktop/Tung/physical-ai26-course-project
export PATH=$HOME/.local/bin:$(echo "$PATH" | tr : '\n' | grep -v anaconda3 | paste -sd:); unset CONDA_PREFIX PYTHONPATH
source scripts/sim_env.sh
Q=logs/seeds/queue.txt; R=logs/seeds/results.tsv; L=logs/seeds/run.log
log() { echo "$(date '+%F %T') $*" >> $L; }
source logs/gpu_guard.sh
pop() { flock $Q.lock bash -c "head -1 $Q; sed -i 1d $Q"; }
run_one() {  # test name ckpt seed -> prints success % or nothing
  local t=$1 n=$2 c=$3 s=$4 f=logs/seeds/${1}_${2}_s${4}.log
  if [ $t = official ]; then
    python scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act --device=cuda --enable_cameras \
      --eval_rounds=100 --num_envs 2 --seed $s --headless --policy_checkpoint_path=$c > $f 2>&1
    grep -a "Final success rate" $f | grep -o "\[[0-9]*/" | tr -d '[/'
  else
    local d=report/rollout_frames/seeds/stable_${n}_s$s; rm -rf $d
    CAPTURE_DIR=$d CAPTURE_EVERY=15 CAPTURE_IMAGES=0 python report/stable_test/rollout_watch.py --task=eval/cup_stacking_eval.py \
      --policy_type=lerobot-act --device=cuda --enable_cameras --eval_rounds=100 --num_envs 2 --seed $s --headless \
      --policy_checkpoint_path=$c > $f 2>&1
    local out=$(python3 report/stack_stats.py $d); local tot=$(echo "$out" | grep -o "stable [0-9]*/[0-9]*")
    [ "${tot#*/}" = 100 ] && echo "$out" | grep -o "stable [0-9]*" | grep -o "[0-9]*"
  fi
}
worker() {
  while true; do
    job=$(pop); [ -z "$job" ] && break
    set -- $job
    for try in 1 2; do
      wait_gpu 9500 0 $L
      r=$(run_one $1 $2 $3 $4)
      if [ -n "$r" ]; then echo "$1 $2 $4 $r" >> $R; log "worker $W: $1 $2 s$4 = $r"; break; fi
      log "worker $W: $1 $2 s$4 FAILED (try $try)"; sleep 30
    done
  done
  log "worker $W done"
}
W=$1 worker
