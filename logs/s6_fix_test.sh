#!/bin/bash
# S6 demo test after raising the transport-recovery height (12/25): 16 tries at each height.
cd ~/Desktop/Tung/physical-ai26-course-project
simenv() { export PATH=$HOME/.local/bin:$(echo "$PATH" | tr : '\n' | grep -v anaconda3 | paste -sd:); unset CONDA_PREFIX PYTHONPATH; source scripts/sim_env.sh >/dev/null 2>&1; export PYTHONUNBUFFERED=1; }
source logs/gpu_guard.sh
for z in 0.25 0.23; do
  wait_gpu 9500 0 logs/s6_pipeline.log
  (simenv; SM_PLACE_DART_Z=$z SM_DART_PROB=0.5 SM_DART_PLACE_PROB=1.0 SM_DEBUG=1 python scripts/datagen/generate.py --task HCIS-CupStacking-InstructFarPink-v0 \
    --num_demos 16 --num_envs 4 --seed 600 --device cuda --enable_cameras --headless > logs/collect_s6_test_z$z.log 2>&1)
  echo "z=$z: $(grep -a 'Round done' logs/collect_s6_test_z$z.log | grep -o '[0-9]*/[0-9]* envs' | awk -F'[/ ]' '{s+=$1;t+=$2}END{print s"/"t}')"
done
