#!/bin/bash
# Advanced task training: ACT baseline (instruction-blind, same settings as act_cup_rel2) and SmolVLA fine-tune
# from lerobot/smolvla_base, both on tung/cup_instruct (672 episodes), both with AMP, run in parallel on one GPU.
cd ~/Desktop/Tung/physical-ai26-course-project
L=logs/instruct_train.log
log() { echo "$(date '+%F %T') $*" >> $L; }
D="--dataset.repo_id=tung/cup_instruct --dataset.root=datasets/tung/cup_instruct --dataset.video_backend=pyav"
log "start"
.venv/bin/lerobot-train $D --dataset.image_transforms.enable=true --policy.type=act --policy.device=cuda --policy.use_amp=true \
  --policy.chunk_size=100 --policy.n_action_steps=100 --batch_size=16 --steps=80000 --save_freq=20000 --log_freq=200 --seed=1000 \
  --num_workers=8 --output_dir=outputs/train/act_instruct --job_name=act_instruct --wandb.enable=false --policy.push_to_hub=false \
  > logs/train_act_instruct.log 2>&1 &
A=$!
sleep 60
.venv/bin/lerobot-train $D --policy.type=smolvla --policy.pretrained_path=lerobot/smolvla_base --policy.device=cuda --policy.use_amp=true \
  --batch_size=32 --steps=30000 --save_freq=10000 --log_freq=200 --seed=1000 \
  --num_workers=8 --output_dir=outputs/train/smolvla_instruct --job_name=smolvla_instruct --wandb.enable=false --policy.push_to_hub=false \
  > logs/train_smolvla_instruct.log 2>&1
log "smolvla exit $?: $(ls outputs/train/smolvla_instruct/checkpoints 2>/dev/null | tr '\n' ' ')"
wait $A
log "act exit $?: $(ls outputs/train/act_instruct/checkpoints 2>/dev/null | tr '\n' ' ')"
