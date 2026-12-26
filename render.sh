#!/usr/bin/env bash
# Renders the show to a video: ./render.sh [output.mp4]
set -euo pipefail
out=$(realpath -m "${1:-pirates_show.mp4}")
cd "$(dirname "$(readlink -f "$0")")"
./build.sh

# The program writes 320x180 frames at 60 fps. Each pixel becomes a 6x6 block.
./pirates_show soundtrack.wav --render-raw |
    ffmpeg -y -loglevel warning -thread_queue_size 1024 \
        -f rawvideo -pix_fmt rgb24 -s 320x180 -r 60 -i - \
        -i soundtrack.wav \
        -vf scale=1920:1080:flags=neighbor \
        -c:v libx264 -preset fast -crf 17 -pix_fmt yuv420p \
        -c:a aac -b:a 192k \
        -shortest -movflags +faststart "$out"
echo "Rendered $out"
