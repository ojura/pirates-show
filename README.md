# Pirates of the Caribbean

> now show me what you can do. open a gnome terminal and make a show. target effort level: ridiculous. theme: pirates of carribean<sup>[1][prompt]</sup>

https://github.com/user-attachments/assets/85c3432f-606f-47d3-835c-07ead3e17f83

A terminal demo in six acts. [MP4, 1080p60, 91.5 seconds](https://github.com/ojura/pirates-show/releases/latest/download/pirates-show.mp4)

## How Gemini killed the Kraken

In the first working version, the Kraken died by fading away.<sup>[2][first]</sup>
Its two rings of teeth kept spinning to the very end, 14 one way
and 10 the other.<sup>[3][teeth]</sup>

By v3 the Kraken could catch two barrels of gunpowder in its mouth
and swallow them.<sup>[4][bite]</sup> Gemini panned the first bite slightly to the left
and the second slightly to the right.<sup>[5][bites]</sup> The two-stage gulp is dead centre.<sup>[6][gulp]</sup>

The verdict on the explosions:

> the moment they blow, it's still just a particle effect without any reaction from the kraken, and the kraken just fades away. that's not _visceral_.<sup>[7][visceral]</sup>

![Two close-ups of the Kraken after the second blast. On the left, two neat rings of teeth. On the right, a split skull, broken fangs and a look of profound regret.](kraken.png)

*Act V at 1:03.25 in both cuts. Left: the first working version. Right: v17.*

Gemini put the new code under the heading **VISCERAL DETONATION KINEMATICS**.
It begins by setting eight floats to zero.<sup>[8][kinematics]</sup>

### Anatomy of suffering

Gemini left stage directions in the v9 source.<sup>[9][v9]</sup> They're in italics below. The entire frame is 320 × 180 pixels.

- *“Chitinous brow line flips V-angry -> ^-agonized scream!”* The inside end of each eyebrow goes up five pixels. The outside end goes down four.<sup>[10][brows]</sup>
- *“Wet catchlight + outer glare that extinguishes completely once eyes cloud & roll back!”* The glare bottoms out at 5%. The cutoff is 4%.<sup>[11][glare]</sup>
- *“Dark glistening ink/soot tears streaming off outer corners when ruptured!”* One line per eye, just over a pixel wide.<sup>[12][tears]</sup>
- *“Suction mist droplets spiraling hungrily into the gaping throat”* At most one new droplet per frame. It flies in a straight line.<sup>[13][mist]</sup>
- *“Violent uncoordinated spasming flails after detonations”* A sine plus a cosine.<sup>[14][flails]</sup>
- *“Notch eaten out of upper-right skull silhouette”* The eating is done by `continue;`<sup>[15][notch]</sup>
- *“HOLD mangled blind-eyed wreck above water”* The eyes finish rolling back at 63.24 seconds.<sup>[16][eyes]</sup> The head starts sinking at 63.30.<sup>[17][sink]</sup>
- *“FINAL DESPERATE CLAW”* The middle element of a three-element array.<sup>[18][claw]</sup>
- *“lush wet seam”* At the waterline, the code checks one pixel higher too.<sup>[19][seam]</sup>

**The gore budget:** 100 particles for 28 fang fragments, 14 oak barrel staves, 16 chunks of charred tissue and 42 globs of ink.<sup>[20][debris]</sup>

### Zero tolerance

- *“zero jagged sawtooth spikes!”* Another sine plus a cosine.<sup>[21][swell]</sup>
- *“zero giraffe spots!”* The cracks in the skull.<sup>[22][spots]</sup>
- *“NO hot-dog spine stripe!”* The highlight on a tentacle.<sup>[23][stripe]</sup>
- *“no round lightbulb!”* Gemini drew the core of each gill flame as a seven-sided polygon on top of an orange circle.<sup>[24][seven]</sup>
- *“zero flat edge!”* In v10 the polygon got an eighth point.<sup>[25][eight]</sup>

### Workplace safety

*“crisp upward jolt without smashing into title letters!”*<sup>[26][jolt]</sup>

It smashed into the title letters.

Claude joined Gemini on v10. They gave `HELLO BEASTIE!` a solid
underside. As the letters fade, the ceiling lifts.<sup>[27][ceiling]</sup>

Claude slowed the collapse in v12.<sup>[28][collapse]</sup> By the time the last tentacle
goes under, the ship in the first version has been sailing into the sunset
for nearly five seconds.

## Terminal playback on Linux

In a terminal with 24-bit colour, each `▀` draws two pixels. The foreground
colour fills the top half of the cell and the background fills the bottom.
A smaller font fits more pixels in the window.

On Ubuntu:

```sh
sudo apt install g++ python3-numpy python3-scipy pipewire-bin
git clone https://github.com/ojura/pirates-show
cd pirates-show
./run_show.sh
```

On the first run, `run_show.sh` compiles the C++ program and runs the Python
scripts that synthesize the score and sound effects. The soundtrack plays
through `pw-play`, `paplay` or `ffplay`. The cannon sound needs `pw-play`.

<kbd>Space</kbd> fires the cannon. <kbd>Q</kbd> ends the show. At the replay prompt, <kbd>R</kbd> starts it again.

`./render.sh pirates-show.mp4` renders the film with FFmpeg. Each pixel becomes a 6 × 6 block.

[prompt]: https://github.com/ojura/pirates-show/commit/6765879cf4b24e632f37e0e150fa74d75892902b "The original request"
[first]: https://github.com/ojura/pirates-show/tree/first-working "First working version"
[teeth]: https://github.com/ojura/pirates-show/blob/first-working/pirates_show.cpp#L962-L973 "The two rings of teeth"
[bite]: https://github.com/ojura/pirates-show/commit/859e61b870892f63cd3c33642bfb63956171963a "The Kraken learns to bite"
[bites]: https://github.com/ojura/pirates-show/blob/v9/gen_audio.py#L501-L504 "Stereo placement of the bites"
[gulp]: https://github.com/ojura/pirates-show/blob/v9/gen_audio.py#L264-L292 "The two stages of the gulp"
[visceral]: https://github.com/ojura/pirates-show/commit/3072c0ba8267a977ee371b132dd0964282b917d6 "The request for a more visceral explosion"
[kinematics]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L3976-L3978 "Visceral detonation kinematics"
[v9]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp "Gemini’s C++ source at v9"
[brows]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L2883-L2892 "Eyebrow movement"
[glare]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L2873-L2881 "Glare intensity and cutoff"
[tears]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L2893-L2898 "Ink tears"
[mist]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L4074-L4083 "Droplet velocity"
[flails]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L2235-L2239 "Tentacle spasms"
[notch]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L2496-L2499 "The notch in the skull"
[eyes]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L4017 "Eye roll timing"
[sink]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L4023-L4026 "The head starts to sink"
[claw]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L4035-L4039 "Timing of the last claw"
[seam]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L4307-L4316 "Foam at the waterline"
[debris]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L4186-L4219 "Debris from the two explosions"
[swell]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L2379-L2381 "The waterline"
[spots]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L2534-L2540 "Glowing fractures"
[stripe]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L2283-L2288 "The highlight along the outer edge"
[seven]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L2585-L2640 "The seven vertices in v9"
[eight]: https://github.com/ojura/pirates-show/blob/v10/pirates_show.cpp#L2675-L2686 "The eight vertices in v10"
[jolt]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L4008 "Recoil in v9"
[ceiling]: https://github.com/ojura/pirates-show/blob/v10/pirates_show.cpp#L4101-L4112 "The title limits the recoil in v10"
[collapse]: https://github.com/ojura/pirates-show/commit/9aa58512e4a1b4ebedb51ef2ed61155b4957f9bf "The slower collapse in v12"
