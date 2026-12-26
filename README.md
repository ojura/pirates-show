# Pirates of the Caribbean, a terminal demo

https://github.com/user-attachments/assets/85c3432f-606f-47d3-835c-07ead3e17f83

**[Download the latest video](https://github.com/ojura/pirates-show/releases/latest/download/pirates-show.mp4)** (1080p, 60 fps)

A 91-second animated show that plays in a terminal, with a ghost ship, a cursed
treasure, a sea battle and a Kraken. One C++ file draws every frame, and a Python
script synthesizes the orchestral soundtrack. It uses no image, model or sound
files.

## Watch it in your terminal

```sh
git clone https://github.com/ojura/pirates-show
cd pirates-show
./run_show.sh
```

The first run builds the program and the sound, which takes a few seconds. You
need:

- Linux and a terminal with 24-bit colour, such as GNOME Terminal
- a C++20 compiler (`g++`)
- Python 3 with NumPy and SciPy
- `pw-play`, `paplay` or `ffplay` for the sound

On Ubuntu:

```sh
sudo apt install g++ python3-numpy python3-scipy pipewire-bin
```

Maximize the window and make the font smaller for a sharper picture. Press
<kbd>Space</kbd> to fire a cannon and <kbd>Q</kbd> to leave.

## Render the video

```sh
./render.sh pirates-show.mp4
```

This also needs `ffmpeg`. Each pixel of the 320x180 picture becomes a 6x6 block in
the 1080p video.

| File | Purpose |
|---|---|
| `pirates_show.cpp` | draws the show and plays it in the terminal |
| `gen_audio.py` | synthesizes the soundtrack, timed to the scenes in `pirates_show.cpp` |
| `gen_cannon_sfx.py` | synthesizes the cannon shot |
| `build.sh` | builds the program and the sound files |
| `run_show.sh` | builds if needed, then plays the show |
| `render.sh` | builds if needed, then renders the video |

To publish a new version, push a tag such as `v20`. GitHub Actions renders the
video and makes the release. The player above needs a separate upload, because
GitHub plays only attachments in a README: drop the new video into a comment box
on GitHub and put the link that appears there at the top of this file.

## How it was made

AI models wrote the show from requests in a chat: Gemini up to v9, and
Claude from v10 on. The history has a commit for each step, with the request that
led to it. `first-working` is the first version that drew correctly in a terminal.
