#!/bin/bash
# Follow-up to smol_abl_train.sh: the unfrozen variant ran out of memory at batch 32 (22.5 GB for the training alone),
# so S2/S3 train at batch 16 for 60k steps (same number of samples as batch 32 x 30k; scheduler decay scaled too).
# Falls back to batch 8 x 120k if batch 16 does not fit either. AMP on. Waits for smol_abl_train.sh (pid $1) to end.
cd ~/Desktop/Tung/physical-ai26-course-project
L=logs/smol_abl_train.log
log() { echo "$(date '+%F %T') $*" >> $L; }
while kill -0 $1 2>/dev/null; do sleep 60; done
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D="--dataset.repo_id=tung/cup_instruct --dataset.root=datasets/tung/cup_instruct --dataset.video_backend=pyav"
AUG="--dataset.image_transforms.enable=true"
UNF="--policy.freeze_vision_encoder=false --policy.train_expert_only=false"
base() {  # <batch> <steps>
  echo "--policy.type=smolvla --policy.pretrained_path=lerobot/smolvla_base --policy.device=cuda --policy.use_amp=true \
  --batch_size=$1 --steps=$2 --policy.scheduler_decay_steps=$2 --policy.scheduler_warmup_steps=$((1000 * 32 / $1)) \
  --save_freq=$(($2 / 3)) --log_freq=200 --seed=1000 --num_workers=8 --wandb.enable=false --policy.push_to_hub=false"
}
S=/tmp/claude-1000/s/673761246540/scratchpad
B=0
for b in 16 8; do
  rm -rf $S/smoke_unf$b
  .venv/bin/lerobot-train $D $(base $b 40) $AUG $UNF --output_dir=$S/smoke_unf$b --job_name=smoke > $S/smoke_unf$b.log 2>&1
  r=$?; log "unfrozen smoke batch $b exit $r"
  if [ $r -eq 0 ]; then B=$b; break; fi
done
if [ $B -eq 0 ]; then log "unfrozen does not fit even at batch 8, S2/S3 skipped"; exit 1; fi
N=$((30000 * 32 / B))
log "S2/S3 at batch $B, $N steps"
train() {  # <name> <extra args...>
  n=$1; shift
  .venv/bin/lerobot-train $D $(base $B $N) "$@" --output_dir=outputs/train/smolvla_$n --job_name=smolvla_$n > logs/train_smolvla_$n.log 2>&1
  log "$n exit $?: $(ls outputs/train/smolvla_$n/checkpoints 2>/dev/null | tr '\n' ' ')"
}
train S2_unf $UNF
train S3_aug_unf $AUG $UNF
log "S2/S3 done"
