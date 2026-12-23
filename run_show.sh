#!/usr/bin/env bash
export TERM=xterm-256color
export COLORTERM=truecolor
sleep 0.25
/tmp/pirates_show/pirates_show /tmp/pirates_show/soundtrack.wav
echo ""
echo -e "\033[38;2;245;198;72m  ☠  THE VOYAGE HAS ENDED. Press [R] to replay or any other key to close...  ☠\033[0m"
read -n 1 -s key
if [[ "$key" == "r" || "$key" == "R" ]]; then
    exec "$0"
fi
