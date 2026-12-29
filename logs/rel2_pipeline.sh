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
# Release fix v2 (align the blue cup itself over the pink cup): collect 1200 -> merge -> train 80k -> evaluate.
nohup bash logs/collect_rel.sh 31 cup_rel2_a > /dev/null 2>&1 &
sleep 90
nohup bash logs/collect_rel.sh 32 cup_rel2_b > /dev/null 2>&1 &
sleep 60
while true; do
  a=$(cnt logs/collect_cup_rel2_a.log); b=$(cnt logs/collect_cup_rel2_b.log)
  if [ $((a+b)) -ge 1200 ]; then
    log "total $a+$b, stopping"
    for p in $(pgrep -f "^python scripts/datagen/generate.py.*tung/cup_rel2_"); do kill -INT $p; done
    break
  fi
  pgrep -f "^python scripts/datagen/generate.py.*tung/cup_rel2_" >/dev/null || { log "collectors gone at $a+$b"; break; }
  sleep 60
done
while pgrep -f "^python scripts/datagen/generate.py.*tung/cup_rel2_" >/dev/null; do sleep 20; done
for f in logs/collect_cup_rel2_a.log logs/collect_cup_rel2_b.log; do log "$f $(grep -a 'Round done' $f | grep -o '[0-9]*/[0-9]* envs' | awk -F'[/ ]' '{s+=$1;t+=$2}END{print s"/"t}')"; done

rm -rf datasets/tung/cup_rel2
HF_LEROBOT_HOME=$PWD/datasets .venv/bin/python - > logs/merge_rel2.log 2>&1 <<'PY'
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.dataset_tools import merge_datasets
ds = [LeRobotDataset(f"tung/{n}", root=f"datasets/tung/{n}", video_backend="pyav") for n in ("cup_rel2_a", "cup_rel2_b")]
m = merge_datasets(ds, output_repo_id="tung/cup_rel2", output_dir="datasets/tung/cup_rel2")
print("merged", m.meta.total_episodes, m.meta.total_frames)
PY
log "$(tail -1 logs/merge_rel2.log)"

.venv/bin/lerobot-train --dataset.repo_id=tung/cup_rel2 --dataset.root=datasets/tung/cup_rel2 --dataset.video_backend=pyav \
  --dataset.image_transforms.enable=true --policy.type=act --policy.device=cuda --policy.use_amp=true --policy.chunk_size=100 \
  --policy.n_action_steps=100 --batch_size=16 --steps=80000 --save_freq=20000 --log_freq=200 --seed=1000 --num_workers=8 \
  --output_dir=outputs/train/act_cup_rel2 --job_name=act_cup_rel2 --wandb.enable=false --policy.push_to_hub=false > logs/train_rel2.log 2>&1
log "training finished: $(ls outputs/train/act_cup_rel2/checkpoints | tr '\n' ' ')"

C=outputs/train/act_cup_rel2/checkpoints/080000/pretrained_model
H=outputs/train/act_cup_rel2_h50; rm -rf $H; mkdir -p $H; cp -r $C $H/
python3 -c "import json;p='$H/pretrained_model/config.json';c=json.load(open(p));c['n_action_steps']=50;json.dump(c,open(p,'w'),indent=2)"
# lane 1: seed 42, lane 2: seed 7 (official + stable, h100 and h50)
(official rel2_80k $C; stable rel2_80k $C; official rel2_80k_h50 $H/pretrained_model; stable rel2_80k_h50 $H/pretrained_model) &
sleep 120
OFFICIAL="${OFFICIAL/--seed 42/--seed 7}"; STABLE="${STABLE/--seed 42/--seed 7}"
official s7_rel2_80k $C; stable s7_rel2_80k $C; official s7_rel2_80k_h50 $H/pretrained_model; stable s7_rel2_80k_h50 $H/pretrained_model
wait
log "all done"
