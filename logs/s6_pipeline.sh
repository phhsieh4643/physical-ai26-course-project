#!/bin/bash
# Advanced task after the basic task (user, 12/23): one GPU job at a time.
#  1. final advanced model (S4 30k): official seeds 1 2 3; 14 s stacking eval (watch mode, as in the basic task)
#     seeds 7 1 2 3 (seed 42 exists) -> 5 seeds for both metrics
#  2. screenshots: S4 30k, seed 42, 10 rounds, watch mode with images
#  3. S6 = transport-phase recovery demos (SM_DART_PLACE_PROB, see cup_stacking.py): small test (16 tries, all
#     perturbed) -> if >= 30% kept: 420 tries pink-on-blue far (InstructFarPink, seed 601, SM_DART_PROB=0.5 and
#     SM_DART_PLACE_PROB=0.5) -> merge with cup_instruct_s5 -> fine-tune S4 30k for 20k steps (AMP, batch 32)
#     -> official seeds 42 7 -> if better than S4 (173/200): seeds 1 2 3 too.
cd ~/Desktop/Tung/physical-ai26-course-project
L=logs/s6_pipeline.log
log() { echo "$(date '+%F %T') $*" >> $L; }
simenv() { export PATH=$HOME/.local/bin:$(echo "$PATH" | tr : '\n' | grep -v anaconda3 | paste -sd:); unset CONDA_PREFIX PYTHONPATH; source scripts/sim_env.sh >/dev/null 2>&1; export PYTHONUNBUFFERED=1; }
source logs/gpu_guard.sh
jlog() { grep -ao "outputs/rollout/[0-9-]*.jsonl" "$1" | tail -1; }
rate() { grep -a "Round done" $1 | grep -o "[0-9]*/[0-9]* envs" | awk -F'[/ ]' '{s+=$1;t+=$2}END{print s"/"t}'; }
official() {  # <name> <ckpt> <seed> -> logs the result, prints successes
  wait_gpu 10000 0 $L
  (simenv; python scripts/rollout.py --task=advanced/eval/cup_stacking_instruct_eval.py --device=cuda --enable_cameras \
    --eval_rounds=100 --num_envs 2 --headless --seed $3 --policy_type=lerobot-smolvla --policy_checkpoint_path=$2 \
    > logs/rollout_instruct_$1_s$3.log 2>&1)
  local j=$(jlog logs/rollout_instruct_$1_s$3.log)
  log "official $1 s$3: $(grep -a Final logs/rollout_instruct_$1_s$3.log) $j"
  log "$(python3 advanced/instruct_stats.py official $j | tail -1)"
  python3 advanced/instruct_stats.py official $j | tail -1 | python3 -c "import json,sys;print(json.load(sys.stdin)['total'][0])"
}
stable() {  # <name> <ckpt> <seed>: 14 s stacking eval (no early termination, judged at 13.75 s)
  local W=report/rollout_frames/instruct/$1_watch_s$3; rm -rf $W
  wait_gpu 10000 0 $L
  (simenv; CAPTURE_DIR=$W CAPTURE_EVERY=15 CAPTURE_IMAGES=0 python report/stable_test/rollout_watch.py \
    --task=advanced/eval/cup_stacking_instruct_eval.py --device=cuda --enable_cameras --eval_rounds=100 --num_envs 2 --headless \
    --seed $3 --policy_type=lerobot-smolvla --policy_checkpoint_path=$2 > logs/watch_instruct_$1_watch_s$3.log 2>&1)
  local j=$(jlog logs/watch_instruct_$1_watch_s$3.log)
  log "14s $1 s$3: $j $(python3 advanced/instruct_stats.py watch $W $j | tail -1)"
}
log "start"
S4=outputs/train/smolvla_S4_dart/checkpoints/030000/pretrained_model
for s in 1 2 3; do official S4_30k $S4 $s > /dev/null; done
for s in 7 1 2 3; do stable S4_30k $S4 $s; done
W=report/rollout_frames/instruct/S4_30k_shots_s42; rm -rf $W
wait_gpu 10000 0 $L
(simenv; CAPTURE_DIR=$W CAPTURE_EVERY=30 CAPTURE_IMAGES=1 python report/stable_test/rollout_watch.py \
  --task=advanced/eval/cup_stacking_instruct_eval.py --device=cuda --enable_cameras --eval_rounds=10 --num_envs 2 --headless \
  --seed 42 --policy_type=lerobot-smolvla --policy_checkpoint_path=$S4 > logs/watch_instruct_S4_30k_shots_s42.log 2>&1)
log "screenshots: $(ls $W 2>/dev/null | wc -l) episodes in $W"

wait_gpu 9500 0 $L
(simenv; SM_DART_PROB=0.5 SM_DART_PLACE_PROB=1.0 SM_DEBUG=1 python scripts/datagen/generate.py --task HCIS-CupStacking-InstructFarPink-v0 \
  --num_demos 16 --num_envs 4 --seed 600 --device cuda --enable_cameras --headless > logs/collect_s6_test.log 2>&1)
T=$(rate logs/collect_s6_test.log); log "S6 test: $T kept"
if [ "$(echo $T | awk -F/ '{print ($2>0 && $1/$2>=0.3)}')" != 1 ]; then log "S6 test below 30%, skip S6"; log "all done"; exit 0; fi
D=datasets/OAO4643; rm -rf $D/cup_dart_farpink2 $D/cup_instruct_s6
wait_gpu 9500 0 $L
(simenv; SM_DART_PROB=0.5 SM_DART_PLACE_PROB=0.5 python scripts/datagen/generate.py --task HCIS-CupStacking-InstructFarPink-v0 \
  --num_demos 420 --num_envs 4 --seed 601 --device cuda --enable_cameras --headless --record --use_lerobot_recorder \
  --lerobot_dataset_repo_id OAO4643/cup_dart_farpink2 > logs/collect_cup_dart_farpink2.log 2>&1)
log "cup_dart_farpink2: $(rate logs/collect_cup_dart_farpink2.log) kept"
HF_LEROBOT_HOME=$PWD/datasets .venv/bin/python - >> $L 2>&1 <<'PY'
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.dataset_tools import merge_datasets
D = "datasets/OAO4643"
ds = [LeRobotDataset(f"OAO4643/{n}", root=f"{D}/{n}", video_backend="pyav") for n in ("cup_instruct_s5", "cup_dart_farpink2")]
m = merge_datasets(ds, output_repo_id="OAO4643/cup_instruct_s6", output_dir=f"{D}/cup_instruct_s6")
print("merged", m.meta.total_episodes, m.meta.total_frames)
PY
log "$(grep -a '^merged' $L | tail -1)"
# batch 32 needs ~9.8 GB; if 12 GB do not free up within 30 min, fall back to batch 16 (~half the memory)
B=32; wait_gpu 12000 1800 $L || { B=16; log "GPU busy: S6 uses batch 16"; wait_gpu 8000 0 $L; }
.venv/bin/lerobot-train --dataset.repo_id=OAO4643/cup_instruct_s6 --dataset.root=$D/cup_instruct_s6 --dataset.video_backend=pyav \
  --policy.type=smolvla --policy.pretrained_path=$S4 --policy.device=cuda --policy.use_amp=true \
  --batch_size=$B --steps=20000 --save_freq=10000 --log_freq=200 --seed=1000 --num_workers=8 --wandb.enable=false --policy.push_to_hub=false \
  --output_dir=outputs/train/smolvla_S6 --job_name=smolvla_S6 > logs/train_smolvla_S6.log 2>&1
log "S6 train exit $?: $(ls outputs/train/smolvla_S6/checkpoints 2>/dev/null | tr '\n' ' ')"
S6=outputs/train/smolvla_S6/checkpoints/020000/pretrained_model
[ -d $S6 ] || { log "no S6 20k checkpoint"; log "all done"; exit 0; }
a=$(official S6_20k $S6 42); b=$(official S6_20k $S6 7); a=${a:-0}; b=${b:-0}
log "S6 20k seeds 42+7: $((a+b))/200 (S4: 173/200)"
stable S6_20k $S6 42; stable S6_20k $S6 7
if [ $((a+b)) -gt 173 ]; then for s in 1 2 3; do official S6_20k $S6 $s > /dev/null; stable S6_20k $S6 $s; done; fi
log "all done"
