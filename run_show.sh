#!/usr/bin/env bash
# Plays the show in this terminal, and builds it first if needed.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
./build.sh
export TERM=xterm-256color
export COLORTERM=truecolor
while true; do
    ./pirates_show
    echo ""
    echo -e "\033[38;2;245;198;72m  ☠  THE VOYAGE HAS ENDED. Press [R] to replay or any other key to close...  ☠\033[0m"
    read -r -n 1 -s key
    [[ $key == [rR] ]] || break
done
