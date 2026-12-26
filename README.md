# Pirates of the Caribbean, a terminal demo in six acts

> now show me what you can do. open a gnome terminal and make a show. [target effort level: ridiculous.][prompt] theme: pirates of carribean

https://github.com/user-attachments/assets/85c3432f-606f-47d3-835c-07ead3e17f83

[MP4, 1080p60, 91.5 seconds](https://github.com/ojura/pirates-show/releases/latest/download/pirates-show.mp4)

## The collected art direction of Gemini, annotated

In the [first working version][first], the Kraken died by fading away.
Its [two rings of teeth][teeth] kept spinning to the very end, 14 one way
and 10 the other.

By [v3][bite] the Kraken could catch two barrels of gunpowder in its mouth
and swallow them. Gemini [panned the first bite][bites] slightly to the left
and the second slightly to the right. The [two-stage gulp][gulp] is dead centre.

[The verdict][visceral] on the explosions:

> the moment they blow, it's still just a particle effect without any reaction from the kraken, and the kraken just fades away. that's not _visceral_.

![Two close-ups of the Kraken after the second blast. On the left, two neat rings of teeth. On the right, a split skull, broken fangs and a look of profound regret.](kraken.png)

*Act V at 1:03.25 in both cuts. Left: the first working version. Right: v17.*

Gemini put the new code under the heading [**VISCERAL DETONATION KINEMATICS**][kinematics].
It begins by setting eight floats to zero.

### Anatomy of suffering

Gemini left stage directions in the [v9 source][v9]. They're in italics below. The entire frame is 320 × 180 pixels.

- *“Chitinous brow line flips V-angry -> ^-agonized scream!”* The inside end of each eyebrow goes [up five pixels][brows]. The outside end goes down four.
- *“Wet catchlight + outer glare that extinguishes completely once eyes cloud & roll back!”* The glare bottoms out at [5%][glare]. The cutoff is 4%.
- *“Dark glistening ink/soot tears streaming off outer corners when ruptured!”* [One line per eye][tears], just over a pixel wide.
- *“Suction mist droplets spiraling hungrily into the gaping throat”* At most [one new droplet per frame][mist]. It flies in a straight line.
- *“Violent uncoordinated spasming flails after detonations”* [A sine plus a cosine.][flails]
- *“Notch eaten out of upper-right skull silhouette”* The eating is done by [`continue;`][notch]
- *“HOLD mangled blind-eyed wreck above water”* The eyes finish rolling back at [63.24 seconds][eyes]. The head starts sinking at [63.30][sink].
- *“FINAL DESPERATE CLAW”* The [middle element][claw] of a three-element array.
- *“lush wet seam”* At the waterline, the code checks [one pixel higher][seam] too.

**The gore budget:** [100 particles][debris] for 28 fang fragments, 14 oak barrel staves, 16 chunks of charred tissue and 42 globs of ink.

### Zero tolerance

- *“zero jagged sawtooth spikes!”* [Another sine plus a cosine.][swell]
- *“zero giraffe spots!”* [The cracks in the skull.][spots]
- *“NO hot-dog spine stripe!”* [The highlight on a tentacle.][stripe]
- *“no round lightbulb!”* Gemini drew the core of each gill flame as a [seven-sided polygon][seven] on top of an orange circle.
- *“zero flat edge!”* In [v10][eight] the polygon got an eighth point.

### Workplace safety

*“[crisp upward jolt without smashing into title letters!][jolt]”*

It smashed into the title letters.

Claude joined Gemini on [v10][ceiling]. They gave `HELLO BEASTIE!` a solid
underside. As the letters fade, the ceiling lifts.

Claude slowed the collapse in [v12][collapse]. By the time the last tentacle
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

[prompt]: https://github.com/ojura/pirates-show/commit/6765879cf4b24e632f37e0e150fa74d75892902b
[first]: https://github.com/ojura/pirates-show/tree/first-working
[teeth]: https://github.com/ojura/pirates-show/blob/first-working/pirates_show.cpp#L962-L973
[bite]: https://github.com/ojura/pirates-show/commit/859e61b870892f63cd3c33642bfb63956171963a
[bites]: https://github.com/ojura/pirates-show/blob/v9/gen_audio.py#L501-L504
[gulp]: https://github.com/ojura/pirates-show/blob/v9/gen_audio.py#L264-L292
[visceral]: https://github.com/ojura/pirates-show/commit/3072c0ba8267a977ee371b132dd0964282b917d6
[kinematics]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L3976-L3978
[v9]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp
[brows]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L2883-L2892
[glare]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L2873-L2881
[tears]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L2893-L2898
[mist]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L4074-L4083
[flails]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L2235-L2239
[notch]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L2496-L2499
[eyes]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L4017
[sink]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L4023-L4026
[claw]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L4035-L4039
[seam]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L4307-L4316
[debris]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L4186-L4219
[swell]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L2379-L2381
[spots]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L2534-L2540
[stripe]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L2283-L2288
[seven]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L2585-L2640
[eight]: https://github.com/ojura/pirates-show/blob/v10/pirates_show.cpp#L2675-L2686
[jolt]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L4008
[ceiling]: https://github.com/ojura/pirates-show/blob/v10/pirates_show.cpp#L4101-L4112
[collapse]: https://github.com/ojura/pirates-show/commit/9aa58512e4a1b4ebedb51ef2ed61155b4957f9bf
