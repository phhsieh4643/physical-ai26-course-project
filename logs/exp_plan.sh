#!/bin/bash
# Report experiments, two GPU lanes (at most one training + one simulator at a time).
#   train lane: rel2 (80k) -> 2x2 ablation models (40k, no aug) -> augmentation models (40k, aug)
#   sim lane:   finish rel2 collection -> collect 4 ablation datasets -> evaluations as models become ready
# Markers in logs/markers/ connect the lanes. Usage: bash logs/exp_plan.sh  (starts both lanes)
cd ~/Desktop/Tung/physical-ai26-course-project
M=logs/markers; mkdir -p $M
S=/tmp/claude-1000/s/673761246540/scratchpad
log() { echo "$(date '+%F %T') $*"; }
simenv() { export PATH=$HOME/.local/bin:$(echo "$PATH" | tr : '\n' | grep -v anaconda3 | paste -sd:); unset CONDA_PREFIX PYTHONPATH; source scripts/sim_env.sh >/dev/null 2>&1; export PYTHONUNBUFFERED=1; }
cnt() { grep -a "Round done" "$1" 2>/dev/null | grep -o "[0-9]*/[0-9]* envs" | awk -F/ '{s+=$1}END{print s+0}'; }
tries() { grep -a "Round done" "$1" 2>/dev/null | grep -o "[0-9]*/[0-9]* envs" | awk -F'[/ ]' '{s+=$1;t+=$2}END{print s"/"t}'; }
wait_for() { while [ ! -f $M/$1 ]; do sleep 60; done; }
ABL="NN:PosNarrow-LightNarrow NW:PosNarrow-LightWide WN:PosWide-LightNarrow WW:PosWide-LightWide"
ABL_N=250

official() {  # <name> <checkpoint> [seed]
  (simenv; python scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act --device=cuda --enable_cameras \
    --eval_rounds=100 --num_envs 2 --seed ${3:-42} --headless --policy_checkpoint_path=$2 > logs/rollout_$1.log 2>&1)
  log "official $1: $(grep -a Final logs/rollout_$1.log)"
}
stable() {  # <name> <checkpoint> [seed]
  rm -rf report/rollout_frames/stable_$1
  (simenv; CAPTURE_DIR=report/rollout_frames/stable_$1 CAPTURE_EVERY=15 python $S/rollout_watch.py --task=eval/cup_stacking_eval.py \
    --policy_type=lerobot-act --device=cuda --enable_cameras --eval_rounds=100 --num_envs 2 --seed ${3:-42} --headless \
    --policy_checkpoint_path=$2 > logs/stable_$1.log 2>&1)
  log "stable $1: $(python3 report/stack_stats.py report/rollout_frames/stable_$1)"
}
h50() {  # <src checkpoint> <dst dir>: copy with n_action_steps=50
  rm -rf $2; mkdir -p $2; cp -r $1 $2/
  python3 -c "import json;p='$2/pretrained_model/config.json';c=json.load(open(p));c['n_action_steps']=50;json.dump(c,open(p,'w'),indent=2)"
}
merge() {  # <out> <in...>
  local out=$1; shift; rm -rf datasets/tung/$out
  HF_LEROBOT_HOME=$PWD/datasets .venv/bin/python - "$out" "$@" > logs/merge_$out.log 2>&1 <<'PY'
import sys
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.dataset_tools import merge_datasets
out, names = sys.argv[1], sys.argv[2:]
ds = [LeRobotDataset(f"tung/{n}", root=f"datasets/tung/{n}", video_backend="pyav") for n in names]
m = merge_datasets(ds, output_repo_id=f"tung/{out}", output_dir=f"datasets/tung/{out}")
print("merged", m.meta.total_episodes, m.meta.total_frames)
PY
  log "merge $out: $(tail -1 logs/merge_$out.log)"
}
train() {  # <dataset> <out name> <steps> <aug true|false>
  .venv/bin/lerobot-train --dataset.repo_id=tung/$1 --dataset.root=datasets/tung/$1 --dataset.video_backend=pyav \
    --dataset.image_transforms.enable=$4 --policy.type=act --policy.device=cuda --policy.use_amp=true --policy.chunk_size=100 \
    --policy.n_action_steps=100 --batch_size=16 --steps=$3 --save_freq=10000 --log_freq=200 --seed=1000 --num_workers=8 \
    --output_dir=outputs/train/$2 --job_name=$2 --wandb.enable=false --policy.push_to_hub=false > logs/train_$2.log 2>&1
  log "trained $2: $(ls outputs/train/$2/checkpoints | tr '\n' ' ')"
}

train_lane() {
  wait_for rel2_data
  train cup_rel2 act_cup_rel2 80000 true; touch $M/rel2_model
  for a in $ABL; do k=${a%%:*}
    wait_for abl_${k}_data
    train cup_abl_$k act_abl_$k 40000 false; touch $M/abl_${k}_model
  done
  for k in WN WW; do
    train cup_abl_$k act_abl_${k}_aug 40000 true; touch $M/abl_${k}_aug_model
  done
  log "train lane done"
}

sim_lane() {
  # 1. Finish the rel2 collection (two collectors already running), stop at 1200 saved demos, merge.
  while true; do
    a=$(cnt logs/collect_cup_rel2_a.log); b=$(cnt logs/collect_cup_rel2_b.log)
    if [ $((a+b)) -ge 1200 ]; then
      log "rel2 total $a+$b, stopping"
      for p in $(pgrep -f "^python scripts/datagen/generate.py.*tung/cup_rel2_"); do kill -INT $p; done; break
    fi
    pgrep -f "^python scripts/datagen/generate.py.*tung/cup_rel2_" >/dev/null || { log "rel2 collectors gone at $a+$b"; break; }
    sleep 60
  done
  while pgrep -f "^python scripts/datagen/generate.py.*tung/cup_rel2_" >/dev/null; do sleep 20; done
  log "rel2 tries: a $(tries logs/collect_cup_rel2_a.log), b $(tries logs/collect_cup_rel2_b.log)"
  merge cup_rel2 cup_rel2_a cup_rel2_b; touch $M/rel2_data

  # 2. Ablation datasets, one collector at a time, $ABL_N saved demos each.
  seed=41
  for a in $ABL; do k=${a%%:*}; t=${a#*:}; seed=$((seed+1))
    (simenv; exec python scripts/datagen/generate.py --task HCIS-CupStacking-Abl-$t-v0 --num_demos 2000 --num_envs 4 --seed $seed \
      --device cuda --enable_cameras --headless --record --use_lerobot_recorder --lerobot_dataset_repo_id tung/cup_abl_$k \
      > logs/collect_cup_abl_$k.log 2>&1) &
    sleep 120
    while [ $(cnt logs/collect_cup_abl_$k.log) -lt $ABL_N ] && pgrep -f "^python scripts/datagen/generate.py.*tung/cup_abl_$k" >/dev/null; do sleep 30; done
    for p in $(pgrep -f "^python scripts/datagen/generate.py.*tung/cup_abl_$k"); do kill -INT $p; done
    wait
    log "abl $k ($t): saved $(tries logs/collect_cup_abl_$k.log)"
    touch $M/abl_${k}_data
  done

  # 3. Training-step curve of the current final model (official eval; 60k and 120k already done).
  for s in 020000 040000 080000 100000; do official final_$s outputs/train/act_cup_final/checkpoints/$s/pretrained_model; done

  # 4. rel2 model: official + stable, h100 and h50, seeds 42 and 7; then its step curve.
  wait_for rel2_model
  C=outputs/train/act_cup_rel2/checkpoints/080000/pretrained_model; h50 $C outputs/train/act_cup_rel2_h50
  for sd in 42 7; do
    official rel2_80k_s$sd $C $sd; stable rel2_80k_s$sd $C $sd
    official rel2_80k_h50_s$sd outputs/train/act_cup_rel2_h50/pretrained_model $sd; stable rel2_80k_h50_s$sd outputs/train/act_cup_rel2_h50/pretrained_model $sd
  done
  for s in 020000 040000 060000; do official rel2_$s outputs/train/act_cup_rel2/checkpoints/$s/pretrained_model; done

  # 5. Ablation and augmentation models: official + stable (seed 42).
  for k in NN NW WN WW WN_aug WW_aug; do
    wait_for abl_${k}_model
    official abl_$k outputs/train/act_abl_$k/checkpoints/040000/pretrained_model
    stable abl_$k outputs/train/act_abl_$k/checkpoints/040000/pretrained_model
  done
  log "sim lane done"
}

case "$1" in
  train) train_lane ;;
  sim) sim_lane ;;
  *) nohup bash $0 train > logs/exp_train_lane.log 2>&1 &
     nohup bash $0 sim > logs/exp_sim_lane.log 2>&1 &
     echo "lanes started" ;;
esac
