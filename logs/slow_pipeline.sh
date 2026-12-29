#!/bin/bash
# 緩降放置示範（SM_SLOW_PLACE=1, see 實驗紀錄 §65): after the advanced-task S5 pipeline (pid $1) ends ->
# small test (40 tries) -> if the demo program still succeeds >= 70% of tries: collect 1500 tries (~1200 demos, as cup_rel2) (one
# collector, 8 envs: leave GPU for the other user) -> train ACT 80k with the cup_rel2 settings (AMP)
# -> official + 14 s evals, seeds 42 7 1 2 3 -> then the deferred evals (queue_later.txt) -> then the S5 watch eval
# (advanced task, after the basic task as the user asked). One GPU job at a time.
# v3 (12/23 10:40): control the cup height, freeze the hand z when seated (v1 pressed 20 steps: 2/40; v2 opened while pressing: 29/40).
cd ~/Desktop/Tung/physical-ai26-course-project
L=logs/slow_pipeline.log
log() { echo "$(date '+%F %T') $*" >> $L; }
simenv() { export PATH=$HOME/.local/bin:$(echo "$PATH" | tr : '\n' | grep -v anaconda3 | paste -sd:); unset CONDA_PREFIX PYTHONPATH; source scripts/sim_env.sh >/dev/null 2>&1; export PYTHONUNBUFFERED=1; }
rate() { grep -a "Round done" $1 | grep -o "[0-9]*/[0-9]* envs" | awk -F'[/ ]' '{s+=$1;t+=$2}END{print s"/"t}'; }
log "start v3"
(simenv; SM_SLOW_PLACE=1 SM_DEBUG=1 python scripts/datagen/generate.py --task HCIS-CupStacking-SingleArm-Wide-v0 --num_demos 40 \
  --num_envs 4 --seed 40 --device cuda --enable_cameras --headless > logs/collect_slow_test.log 2>&1)
T=$(rate logs/collect_slow_test.log); log "test: $T succeeded"
if [ $(echo $T | awk -F/ '{print ($2>0 && $1/$2>=0.7)}') != 1 ]; then log "test below 70%, stop"; exit 1; fi
D=datasets/OAO4643/cup_slow; rm -rf $D
(simenv; SM_SLOW_PLACE=1 python scripts/datagen/generate.py --task HCIS-CupStacking-SingleArm-Wide-v0 --num_demos 1500 \
  --num_envs 8 --seed 41 --device cuda --enable_cameras --headless --record --use_lerobot_recorder \
  --lerobot_dataset_repo_id OAO4643/cup_slow > logs/collect_cup_slow.log 2>&1)
log "cup_slow: $(rate logs/collect_cup_slow.log) saved/tries; $(du -sh $D | cut -f1)"
.venv/bin/lerobot-train --dataset.repo_id=OAO4643/cup_slow --dataset.root=$D --dataset.video_backend=pyav \
  --dataset.image_transforms.enable=true --policy.type=act --policy.device=cuda --policy.use_amp=true --policy.chunk_size=100 \
  --policy.n_action_steps=100 --batch_size=16 --steps=80000 --save_freq=20000 --log_freq=200 --seed=1000 --num_workers=8 \
  --output_dir=outputs/train/act_cup_slow --job_name=act_cup_slow --wandb.enable=false --policy.push_to_hub=false > logs/train_slow.log 2>&1
log "train exit $?: $(ls outputs/train/act_cup_slow/checkpoints 2>/dev/null | tr '\n' ' ')"
C=outputs/train/act_cup_slow/checkpoints/080000/pretrained_model
[ -d $C ] || { log "no 80k checkpoint, stop"; exit 1; }
Q=logs/seeds/queue.txt
flock $Q.lock bash -c "for s in 42 7 1 2 3; do echo \"official slow80k $C \$s\"; echo \"stable slow80k $C \$s\"; done >> $Q; cat logs/seeds/queue_later.txt >> $Q; : > logs/seeds/queue_later.txt"
log "evals queued"
bash logs/seeds_run.sh 1 > logs/seeds/w_slow.out 2>&1
log "basic-task evals done; S5 watch next"
bash logs/s5_resume_watch.sh 0
log "all done"
