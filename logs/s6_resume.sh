#!/bin/bash
# S6 resumed after the transport-recovery height fix (12/25): $1 = SM_PLACE_DART_Z chosen from logs/s6_fix_test.out.
# Same steps as s6_pipeline.sh step 3 (collect 420 -> merge -> fine-tune S4 20k -> evals), skipping steps 1-2 (done).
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
export SM_PLACE_DART_Z=$1
log "S6 resume: SM_PLACE_DART_Z=$1"
S4=outputs/train/smolvla_S4_dart/checkpoints/030000/pretrained_model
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
