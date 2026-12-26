#!/usr/bin/env bash
# Builds the program and synthesizes its sound files. Skips whatever is up to date.
# CXX and ARCH select the compiler and the value of -march.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

outdated() { # output, then the files it is made from
    local out=$1 src; shift
    [[ -e $out ]] || return 0
    for src in "$@"; do [[ $src -nt $out ]] && return 0; done
    return 1
}

jobs=()
if outdated pirates_show pirates_show.cpp; then
    echo "Compiling pirates_show"
    "${CXX:-g++}" -O3 -march="${ARCH:-native}" -std=c++20 -Wall -Wextra -Werror \
        -o pirates_show pirates_show.cpp -lm -pthread & jobs+=($!)
fi
# The soundtrack follows the timeline in pirates_show.cpp.
if outdated soundtrack.wav gen_audio.py pirates_show.cpp; then
    python3 gen_audio.py & jobs+=($!)
fi
if outdated cannon_sfx.wav gen_cannon_sfx.py; then
    python3 gen_cannon_sfx.py & jobs+=($!)
fi
for job in "${jobs[@]}"; do wait "$job"; done
