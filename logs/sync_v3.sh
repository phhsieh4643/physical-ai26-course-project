#!/bin/bash
# Keep v3 (random-add control) at the same number of added episodes as v2 (targeted).
# v3 is paused (SIGSTOP) whenever it is ahead of v2, resumed when v2 catches up, and
# stopped cleanly (SIGINT = Ctrl+C, which flushes the dataset) once v2 has finished and
# v3 has reached v2's final count.
cd "$(dirname "$0")/.."
cnt() { grep -a -c " success\." "$1" 2>/dev/null || echo 0; }
while true; do
  p3=$(pgrep -f "^python scripts/datagen/generate.py.*tung/cup_v3" | head -1)
  [ -z "$p3" ] && { echo "$(date +%T) v3 exited"; break; }
  p2=$(pgrep -f "^python scripts/datagen/generate.py.*tung/cup_v2" | head -1)
  n2=$(cnt logs/collect_v2.log); n3=$(cnt logs/collect_v3.log)
  if [ "$n3" -ge "$n2" ]; then
    if [ -z "$p2" ]; then
      kill -CONT "$p3"; kill -INT "$p3"
      echo "$(date +%T) v2 done ($n2); v3 at $n3 -> SIGINT"; sleep 120; continue
    fi
    kill -STOP "$p3"; st=paused
  else
    kill -CONT "$p3"; st=running
  fi
  echo "$(date +%T) v2=$n2 v3=$n3 v3:$st"
  sleep 30
done
