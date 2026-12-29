#!/bin/bash
# SmolVLA ablation (advanced task). Failure analysis: grasps close 3-5 cm off the cup centre (localisation), not
# instruction or gripper timing. Variants vs S0 (smolvla_instruct, 30k, frozen VLM, no aug):
#   S1 = + image augmentation, S2 = unfrozen VLM incl. vision encoder, S3 = both. All 30k steps, batch 32, AMP on.
# Waits for the running evaluation pipeline (pid given as $1), memory-tests S2, then trains S1+S2 in parallel, then S3.
cd ~/Desktop/Tung/physical-ai26-course-project
L=logs/smol_abl_train.log
log() { echo "$(date '+%F %T') $*" >> $L; }
while kill -0 $1 2>/dev/null; do sleep 60; done
log "eval pipeline finished, start"
D="--dataset.repo_id=tung/cup_instruct --dataset.root=datasets/tung/cup_instruct --dataset.video_backend=pyav"
BASE="--policy.type=smolvla --policy.pretrained_path=lerobot/smolvla_base --policy.device=cuda --policy.use_amp=true \
  --batch_size=32 --steps=30000 --save_freq=10000 --log_freq=200 --seed=1000 --num_workers=8 --wandb.enable=false --policy.push_to_hub=false"
AUG="--dataset.image_transforms.enable=true"
UNF="--policy.freeze_vision_encoder=false --policy.train_expert_only=false"
train() {  # <name> <extra args...>
  n=$1; shift
  .venv/bin/lerobot-train $D $BASE "$@" --output_dir=outputs/train/smolvla_$n --job_name=smolvla_$n > logs/train_smolvla_$n.log 2>&1
  log "$n exit $?: $(ls outputs/train/smolvla_$n/checkpoints 2>/dev/null | tr '\n' ' ')"
}
# memory test of the unfrozen variant (the heaviest)
S=/tmp/claude-1000/s/673761246540/scratchpad; rm -rf $S/smoke_unf
base=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
(while sleep 3; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; done > $S/smoke_unf_mem.txt) & M=$!
.venv/bin/lerobot-train $D ${BASE/--steps=30000/--steps=40} $AUG $UNF --output_dir=$S/smoke_unf --job_name=smoke_unf > $S/smoke_unf.log 2>&1
r=$?; kill $M
peak=$(( $(sort -n $S/smoke_unf_mem.txt | tail -1) - base ))
log "S3 smoke exit $r, peak ${peak} MiB above baseline ${base}, $(grep -ao 'step:40 [^\r]*' $S/smoke_unf.log | cut -c1-80)"
if [ $r -ne 0 ]; then log "unfrozen smoke failed, training only S1"; train S1_aug $AUG; exit; fi
# S1 ~9.8 GB + eval lane ~6.7 GB: run S2 beside them only if it needs < 7 GB, otherwise one at a time.
if [ "$peak" -lt 7000 ]; then
  (train S1_aug $AUG) & sleep 60; train S2_unf $UNF; wait; train S3_aug_unf $AUG $UNF
else
  train S1_aug $AUG; train S2_unf $UNF; train S3_aug_unf $AUG $UNF
fi
log "all done"
