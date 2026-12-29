#!/bin/bash
# Stitch captured rollout frames (every 15 steps = 4 fps = real time) into front|wrist mp4 videos.
# Usage: bash report/make_videos.sh <policy> <episode>   e.g. v2 ep000
cd "$(dirname "$0")/.."
p=$1; e=$2; d=report/rollout_frames/$p/$e; [ -d $d ] || d=report/rollout_frames/old_$p/$e
ffmpeg -y -loglevel error -framerate 12 -pattern_type glob -i "$d/front_*.png" -framerate 12 -pattern_type glob -i "$d/wrist_*.png" \
  -filter_complex "[0]scale=-2:480[a];[1]scale=-2:480[b];[a][b]hstack,drawtext=fontfile=/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc:text='$p $e  t=%{eif\:n/12\:d}s':x=10:y=10:fontsize=28:fontcolor=white:box=1:boxcolor=black@0.5" \
  -c:v libx264 -pix_fmt yuv420p -r 12 report/videos/${p}_${e}.mp4
echo report/videos/${p}_${e}.mp4
