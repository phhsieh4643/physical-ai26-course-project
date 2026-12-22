#!/bin/bash
# Runs next to final training (1 sim at a time): verify final data, compare v2_aug, horizon tests.
cd ~/Desktop/Tung/physical-ai26-course-project
export PATH=$HOME/.local/bin:$(echo "$PATH" | tr : '\n' | grep -v anaconda3 | paste -sd:); unset CONDA_PREFIX PYTHONPATH
source scripts/sim_env.sh
export PYTHONUNBUFFERED=1
SP="my_specs/object_pose.ttl my_specs/image_augmentation.ttl"
uv run python scripts/store.py ingest --dataset datasets/tung/cup_final > logs/ingest_final.log 2>&1
uv run python scripts/store.py verify --store stores/cup_final --spec $SP my_specs/object_property.ttl --format text > logs/verify_final_3axes.log 2>&1
uv run python scripts/store.py compare --store stores/cup_v2 --spec $SP --rollout-log outputs/rollout/20261216-003608.jsonl --format text > logs/compare_v2_aug.log 2>&1
echo "$(date) verify/compare done"
R="python scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act --device=cuda --enable_cameras --eval_rounds=100 --num_envs 2 --seed 42 --headless"
$R --policy_checkpoint_path=outputs/train/act_cup_v2_aug/checkpoints/last/pretrained_model --policy_action_horizon 25 > logs/rollout_v2_aug_h25.log 2>&1
echo "$(date) h25: $(grep -a Final logs/rollout_v2_aug_h25.log)"
$R --policy_checkpoint_path=outputs/train/act_cup_v2_aug_te/pretrained_model > logs/rollout_v2_aug_te.log 2>&1
echo "$(date) te: $(grep -a Final logs/rollout_v2_aug_te.log)"
