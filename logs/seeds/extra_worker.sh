#!/bin/bash
# Opportunistic 2nd eval worker (user: speed up the basic task, 12/23). After slow_pipeline.sh queues its evals,
# start one more seeds_run.sh worker only when the GPU has >= 11.5 GB free (one eval ~7.4 GB, so >= 4 GB stays
# free for the other user). Started at most once; exits when the queue is empty.
cd ~/Desktop/Tung/physical-ai26-course-project
L=logs/seeds/run.log; Q=logs/seeds/queue.txt
until grep -q "evals queued" logs/slow_pipeline.log 2>/dev/null; do sleep 60; done
sleep 600   # let worker 1 start its first job, so the free-memory reading includes it
while [ -s $Q ]; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if [ "$free" -ge 11500 ]; then
    echo "$(date '+%F %T') extra worker 2 starts (GPU free ${free} MiB)" >> $L
    exec bash logs/seeds_run.sh 2 > logs/seeds/w_extra.out 2>&1
  fi
  sleep 120
done
echo "$(date '+%F %T') extra worker not needed (queue empty)" >> $L
