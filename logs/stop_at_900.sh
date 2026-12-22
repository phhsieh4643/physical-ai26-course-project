#!/bin/bash
# Stop both wide collectors (SIGINT = clean flush) once they hold 900 saved episodes together.
cnt() { grep -a "Round done" "$1" 2>/dev/null | grep -o "[0-9]*/[0-9]* envs" | awk -F/ '{s+=$1}END{print s+0}'; }
while true; do
  a=$(cnt logs/collect_wide_extra.log); b=$(cnt logs/collect_wide_extra2.log)
  if [ $((a+b)) -ge 900 ]; then
    echo "$(date) total $a+$b, stopping"
    for p in $(pgrep -f "^python scripts/datagen/generate.py.*tung/cup_wide_extra"); do kill -INT $p; done
    break
  fi
  pgrep -f "^python scripts/datagen/generate.py.*tung/cup_wide_extra" >/dev/null || { echo "$(date) collectors gone at $a+$b"; break; }
  sleep 30
done
