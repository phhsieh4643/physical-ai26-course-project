#!/bin/bash
# Release-fix pipeline: baseline stable-stack test -> 2nd collector -> stop at 1200 -> merge -> train -> official + stable-stack evals.
cd ~/Desktop/Tung/physical-ai26-course-project
log() { echo "$(date '+%F %T') $*"; }
simenv() { export PATH=$HOME/.local/bin:$(echo "$PATH" | tr : '\n' | grep -v anaconda3 | paste -sd:); unset CONDA_PREFIX PYTHONPATH; source scripts/sim_env.sh >/dev/null 2>&1; export PYTHONUNBUFFERED=1; }
S=/tmp/claude-1000/s/673761246540/scratchpad
OFFICIAL="scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act --device=cuda --enable_cameras --eval_rounds=100 --num_envs 2 --seed 42 --headless"
STABLE="$S/rollout_watch.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act --device=cuda --enable_cameras --eval_rounds=100 --num_envs 2 --seed 42 --headless"
stable() {  # <name> <checkpoint>
  rm -rf report/rollout_frames/stable_$1
  (simenv; CAPTURE_DIR=report/rollout_frames/stable_$1 CAPTURE_EVERY=15 python $STABLE --policy_checkpoint_path=$2 > logs/stable_$1.log 2>&1)
  log "stable $1: $(python3 report/stack_stats.py report/rollout_frames/stable_$1)"
}
official() {  # <name> <checkpoint>
  (simenv; python $OFFICIAL --policy_checkpoint_path=$2 > logs/rollout_$1.log 2>&1)
  log "official $1: $(grep -a Final logs/rollout_$1.log)"
}
cnt() { grep -a "Round done" "$1" 2>/dev/null | grep -o "[0-9]*/[0-9]* envs" | awk -F/ '{s+=$1}END{print s+0}'; }

while pgrep -f "^bash logs/watch_sweep\.sh" >/dev/null; do sleep 30; done
log "sweep: $(python3 report/stack_stats.py report/rollout_frames/watch_te report/rollout_frames/watch_h50 report/rollout_frames/watch_h25 | tr '\n' ' ')"

# 1. Baseline: current final model (60k), 100 episodes, same seed as the official eval.
stable final60k outputs/train/act_cup_final/checkpoints/060000/pretrained_model

# 2. Second collector, then stop both at 1200 saved demos.
nohup bash logs/collect_rel.sh 7 cup_rel_b > /dev/null 2>&1 &
log "collector b started"
while true; do
  a=$(cnt logs/collect_cup_rel_a.log); b=$(cnt logs/collect_cup_rel_b.log)
  if [ $((a+b)) -ge 1200 ]; then
    log "total $a+$b, stopping"
    for p in $(pgrep -f "^python scripts/datagen/generate.py.*tung/cup_rel_"); do kill -INT $p; done
    break
  fi
  pgrep -f "^python scripts/datagen/generate.py.*tung/cup_rel_" >/dev/null || { log "collectors gone at $a+$b"; break; }
  sleep 60
done
while pgrep -f "^python scripts/datagen/generate.py.*tung/cup_rel_" >/dev/null; do sleep 20; done
log "collection finished"

# 3. Merge.
rm -rf datasets/tung/cup_rel
HF_LEROBOT_HOME=$PWD/datasets .venv/bin/python - > logs/merge_rel.log 2>&1 <<'PY'
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.dataset_tools import merge_datasets
ds = [LeRobotDataset(f"tung/{n}", root=f"datasets/tung/{n}", video_backend="pyav") for n in ("cup_rel_a", "cup_rel_b")]
m = merge_datasets(ds, output_repo_id="tung/cup_rel", output_dir="datasets/tung/cup_rel")
print("merged", m.meta.total_episodes, m.meta.total_frames)
PY
log "$(tail -1 logs/merge_rel.log)"

# 4. Train (same settings as act_cup_final; 80k steps, checkpoints every 20k).
.venv/bin/lerobot-train --dataset.repo_id=tung/cup_rel --dataset.root=datasets/tung/cup_rel --dataset.video_backend=pyav \
  --dataset.image_transforms.enable=true --policy.type=act --policy.device=cuda --policy.use_amp=true --policy.chunk_size=100 \
  --policy.n_action_steps=100 --batch_size=16 --steps=80000 --save_freq=20000 --log_freq=200 --seed=1000 --num_workers=8 \
  --output_dir=outputs/train/act_cup_rel --job_name=act_cup_rel --wandb.enable=false --policy.push_to_hub=false > logs/train_rel.log 2>&1
log "training finished: $(ls outputs/train/act_cup_rel/checkpoints | tr '\n' ' ')"

# 5. Evaluate 60k and 80k: official (teacher's eval) and stable stack after release.
C=outputs/train/act_cup_rel/checkpoints
for k in 060000 080000; do
  official rel_$k $C/$k/pretrained_model
  stable rel_$k $C/$k/pretrained_model
done
log "all done"
