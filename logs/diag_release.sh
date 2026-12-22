#!/bin/bash
cd ~/Desktop/Tung/physical-ai26-course-project
while pgrep -f "^bash logs/seed7_eval\.sh" >/dev/null; do sleep 30; done
sleep 60
export PATH=$HOME/.local/bin:$(echo "$PATH" | tr : '\n' | grep -v anaconda3 | paste -sd:); unset CONDA_PREFIX PYTHONPATH
source scripts/sim_env.sh >/dev/null 2>&1; export PYTHONUNBUFFERED=1
cd /tmp/claude-1000/s/673761246540/scratchpad
python diag_release.py --num_envs 4 --rounds 10 --device cuda --enable_cameras --headless 2>&1 | grep -a "^R[0-9]" > ~/Desktop/Tung/physical-ai26-course-project/logs/diag_release.log
echo "$(date) diag done"
