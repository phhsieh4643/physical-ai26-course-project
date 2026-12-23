#!/bin/bash
# The S5 watch eval (seed 42) was stopped so the basic task (緩降放置 + deferred evals) runs first.
# Run it after the basic-task chain (pid $1: slow_pipeline.sh -> seeds_run.sh) ends. Same commands as s5_pipeline.sh.
cd ~/Desktop/Tung/physical-ai26-course-project
L=logs/s5_pipeline.log
log() { echo "$(date '+%F %T') $*" >> $L; }
simenv() { export PATH=$HOME/.local/bin:$(echo "$PATH" | tr : '\n' | grep -v anaconda3 | paste -sd:); unset CONDA_PREFIX PYTHONPATH; source scripts/sim_env.sh >/dev/null 2>&1; export PYTHONUNBUFFERED=1; }
jlog() { grep -ao "outputs/rollout/[0-9-]*.jsonl" "$1" | tail -1; }
[ "$1" != 0 ] && while kill -0 $1 2>/dev/null; do sleep 60; done
while pgrep -f "bash logs/seeds_run.sh" >/dev/null; do sleep 60; done  # an extra eval worker may still be running
source logs/gpu_guard.sh; wait_gpu 10000 0 $L
C=outputs/train/smolvla_S5/checkpoints/010000/pretrained_model
A="--task=advanced/eval/cup_stacking_instruct_eval.py --device=cuda --enable_cameras --eval_rounds=100 --num_envs 2 --headless --seed 42 --policy_type=lerobot-smolvla --policy_checkpoint_path=$C"
W=report/rollout_frames/instruct/S5_10k_watch_s42; rm -rf $W
(simenv; CAPTURE_DIR=$W CAPTURE_EVERY=15 CAPTURE_IMAGES=0 python report/stable_test/rollout_watch.py $A > logs/watch_instruct_S5_10k_watch_s42.log 2>&1)
log "watch S5_10k_watch_s42: $(jlog logs/watch_instruct_S5_10k_watch_s42.log)"
log "$(python3 advanced/instruct_stats.py watch $W $(jlog logs/watch_instruct_S5_10k_watch_s42.log) | tail -1)"
log "all done"
bash logs/s6_pipeline.sh  # advanced-task improvements after the basic task (user, 12/23)
