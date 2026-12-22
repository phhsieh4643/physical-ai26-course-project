#!/bin/bash
# Deferred evals (8萬步 50 步副本、各訓練步數): run after the advanced-task S5 pipeline (pid $1) ends,
# so that only one GPU job runs at a time and S5 is not delayed (deadline 12/25).
cd ~/Desktop/Tung/physical-ai26-course-project
while kill -0 $1 2>/dev/null; do sleep 60; done
flock logs/seeds/queue.txt.lock bash -c "cat logs/seeds/queue_later.txt >> logs/seeds/queue.txt && : > logs/seeds/queue_later.txt"
echo "$(date '+%F %T') resume deferred evals after S5" >> logs/seeds/run.log
exec bash logs/seeds_run.sh 1 > logs/seeds/w_resume.out 2>&1
