#!/bin/bash
# Advanced task, improvement S5 (see 實驗紀錄 §55-56).
# Why: S4 watch run (seed 42) - pink-on-blue fails mostly by a short carry (11/49: lowers ~6 cm before the
# blue cup, start distance 27-31 cm); with start distance > 25 cm pink-on-blue reaches the stack 8/16 vs
# blue-on-pink 20/24, and cup_instruct_dart has fewer such demos (pink-on-blue 140/512 vs 230/624).
# Steps (one GPU job at a time, another user's job is on the GPU):
#   wait for the 14 s eval worker (pid $1) -> collect ~420 DART tries, pink on blue only, cups >= 25 cm apart
#   -> drop the 38 demos the instruction_direction verifier flags (logs/instruct_dart_not_following.json)
#   -> merge -> fine-tune S4 30k for 10k more steps (AMP) -> official eval seed 42 and 7 -> watch seed 42.
cd ~/Desktop/Tung/physical-ai26-course-project
L=logs/s5_pipeline.log
log() { echo "$(date '+%F %T') $*" >> $L; }
simenv() { export PATH=$HOME/.local/bin:$(echo "$PATH" | tr : '\n' | grep -v anaconda3 | paste -sd:); unset CONDA_PREFIX PYTHONPATH; source scripts/sim_env.sh >/dev/null 2>&1; export PYTHONUNBUFFERED=1; }
while kill -0 $1 2>/dev/null; do sleep 60; done
log "start"
D=datasets/OAO4643
rm -rf $D/cup_dart_farpink
(simenv; SM_DART_PROB=0.5 python scripts/datagen/generate.py --task HCIS-CupStacking-InstructFarPink-v0 --num_demos 420 --num_envs 4 --seed 501 \
  --device cuda --enable_cameras --headless --record --use_lerobot_recorder \
  --lerobot_dataset_repo_id OAO4643/cup_dart_farpink > logs/collect_cup_dart_farpink.log 2>&1)
log "cup_dart_farpink: $(grep -ac 'success\.' logs/collect_cup_dart_farpink.log) saved / $(grep -ac 'Data Usage' logs/collect_cup_dart_farpink.log) tries"
rm -rf $D/cup_instruct_dart_clean $D/cup_instruct_s5
HF_LEROBOT_HOME=$PWD/datasets .venv/bin/python - >> $L 2>&1 <<'PY'
import json
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.dataset_tools import delete_episodes, merge_datasets
D = "datasets/OAO4643"
bad = json.load(open("logs/instruct_dart_not_following.json"))
src = LeRobotDataset("OAO4643/cup_instruct_dart", root=f"{D}/cup_instruct_dart", video_backend="pyav")
clean = delete_episodes(src, bad, output_dir=f"{D}/cup_instruct_dart_clean", repo_id="OAO4643/cup_instruct_dart_clean")
print("clean", clean.meta.total_episodes, clean.meta.total_frames)
far = LeRobotDataset("OAO4643/cup_dart_farpink", root=f"{D}/cup_dart_farpink", video_backend="pyav")
m = merge_datasets([clean, far], output_repo_id="OAO4643/cup_instruct_s5", output_dir=f"{D}/cup_instruct_s5")
print("merged", m.meta.total_episodes, m.meta.total_frames)
PY
log "$(grep -a 'clean\|merged' $L | tail -2 | tr '\n' ' ')"
.venv/bin/lerobot-train --dataset.repo_id=OAO4643/cup_instruct_s5 --dataset.root=$D/cup_instruct_s5 --dataset.video_backend=pyav \
  --policy.type=smolvla --policy.pretrained_path=outputs/train/smolvla_S4_dart/checkpoints/030000/pretrained_model \
  --policy.device=cuda --policy.use_amp=true \
  --batch_size=32 --steps=10000 --save_freq=5000 --log_freq=200 --seed=1000 --num_workers=8 --wandb.enable=false --policy.push_to_hub=false \
  --output_dir=outputs/train/smolvla_S5 --job_name=smolvla_S5 > logs/train_smolvla_S5.log 2>&1
log "S5 exit $?: $(ls outputs/train/smolvla_S5/checkpoints 2>/dev/null | tr '\n' ' ')"
jlog() { grep -ao "outputs/rollout/[0-9-]*.jsonl" "$1" | tail -1; }
run() {  # <name> <ckpt> <seed> <watch 0/1>  (same rollout as smol_abl_eval2.sh)
  A="--task=advanced/eval/cup_stacking_instruct_eval.py --device=cuda --enable_cameras --eval_rounds=100 --num_envs 2 --headless --seed $3 --policy_type=lerobot-smolvla --policy_checkpoint_path=$2"
  if [ "$4" = 0 ]; then
    (simenv; python scripts/rollout.py $A > logs/rollout_instruct_$1.log 2>&1)
    log "official $1: $(grep -a Final logs/rollout_instruct_$1.log) $(jlog logs/rollout_instruct_$1.log)"
    log "$(python3 advanced/instruct_stats.py official $(jlog logs/rollout_instruct_$1.log) | tail -1)"
  else
    W=report/rollout_frames/instruct/$1; rm -rf $W
    (simenv; CAPTURE_DIR=$W CAPTURE_EVERY=15 CAPTURE_IMAGES=0 python report/stable_test/rollout_watch.py $A > logs/watch_instruct_$1.log 2>&1)
    log "watch $1: $(jlog logs/watch_instruct_$1.log)"
    log "$(python3 advanced/instruct_stats.py watch $W $(jlog logs/watch_instruct_$1.log) | tail -1)"
  fi
}
S5=outputs/train/smolvla_S5/checkpoints
if [ -d $S5/010000/pretrained_model ]; then
  run S5_10k_s42 $S5/010000/pretrained_model 42 0
  run S5_10k_s7  $S5/010000/pretrained_model 7 0
  run S5_10k_watch_s42 $S5/010000/pretrained_model 42 1
fi
log "all done"
