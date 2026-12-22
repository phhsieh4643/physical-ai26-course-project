#!/bin/bash
# Verification stores for the datasets the report's final models use: cup_rel2 (Entry Level final model),
# cup_instruct_dart (Advanced Level best model). CPU only. Results in logs/verify_<name>.log.
cd ~/Desktop/Tung/physical-ai26-course-project
UV=~/.local/bin/uv
for n in cup_rel2 cup_instruct_dart; do
  SPECS="my_specs/object_pose.ttl my_specs/image_augmentation.ttl my_specs/object_property.ttl"
  [ $n = cup_instruct_dart ] && SPECS="my_specs/instruction_direction.ttl $SPECS"
  $UV run python scripts/store.py ingest --dataset datasets/tung/$n > logs/verify_$n.log 2>&1
  $UV run python scripts/store.py verify --store stores/$n --spec $SPECS --format text >> logs/verify_$n.log 2>&1
  echo "exit $?" >> logs/verify_$n.log
done
