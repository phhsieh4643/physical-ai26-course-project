# GPU guard (user, 12/23: never let the GPU run out, keep room for the other user).
# wait_gpu <MiB> [timeout_s] [log file]: wait until the GPU has at least <MiB> free; 0 when it does, 1 on timeout.
# Needs (measured, see 實驗紀錄): ACT eval / data collection (4 envs) ~7.4-7.9 GB, SmolVLA training batch 32 ~9.8 GB;
# callers ask for need + 2 GB so the other user keeps a margin.
wait_gpu() {
  local need=$1 timeout=${2:-0} log=${3:-/dev/null} waited=0 free
  while true; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$free" -ge "$need" ] && return 0
    [ $waited = 0 ] && echo "$(date '+%F %T') waiting for GPU: ${free} MiB free, need ${need}" >> $log
    [ "$timeout" -gt 0 ] && [ $waited -ge "$timeout" ] && return 1
    sleep 60; waited=$((waited + 60))
  done
}
