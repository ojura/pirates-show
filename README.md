# Pirates of the Caribbean

> now show me what you can do. open a gnome terminal and make a show. target effort level: ridiculous. theme: pirates of carribean<sup>[1][prompt]</sup>

https://github.com/user-attachments/assets/85c3432f-606f-47d3-835c-07ead3e17f83

A terminal demo in six acts. [MP4, 1080p60, 91.5 seconds](https://github.com/ojura/pirates-show/releases/latest/download/pirates-show.mp4)

## Art direction by Gemini

Gemini wrote the show through v9. The stage directions in italics are comments
from the source.<sup>[2][v9]</sup> The entire frame is 320 × 180 pixels.

<table>
<tr>
<td width="34%"><img src="stills/compass.png" alt="The compass needle pointing up in the moonlight"></td>
<td>

**Act I**<br>
*“Enchanted wobbling needle that seeks what your heart desires most!”*

It settles on `−π/2`. North.<sup>[3][compass]</sup>

</td>
</tr>
<tr>
<td><img src="stills/storm.png" alt="The Black Pearl in a storm"></td>
<td>

**Act II**<br>
*“ZERO rubber-sheet paste!”*<sup>[4][paste]</sup>

The sea drew a complaint: “like teal paste moving through space”.<sup>[5][feedback]</sup> By v9, “paste” was a technical term.

</td>
</tr>
<tr>
<td><img src="stills/skull.png" alt="The green skull above the gold in the cave"></td>
<td>

**Act III**<br>
*“Classic BIG hollow menacing eye sockets!”*

Gemini uses “menacing” seven times in the code for the skull. Once for the jaw, once for the crown and five times for the eyes.<sup>[6][menace]</sup>

</td>
</tr>
<tr>
<td><img src="stills/cannons.png" alt="A cannonball flying between the Black Pearl and the Flying Dutchman"></td>
<td>

**Act IV**<br>
*“Parabolic flying cannonball!”*

The program recalculates both ends of the arc as the ships move. Even the ship that fired the ball can still steer it.<sup>[7][ball]</sup>

</td>
</tr>
</table>

## How Gemini killed the Kraken

In the first working version, the Kraken died by fading away.<sup>[8][first]</sup>
Its two rings of teeth kept spinning to the very end, 14 one way
and 10 the other.<sup>[9][teeth]</sup>

By v3 the Kraken could catch two barrels of gunpowder in its mouth
and swallow them.<sup>[10][bite]</sup> Gemini panned the first bite slightly to the left
and the second slightly to the right.<sup>[11][bites]</sup> The two-stage gulp is dead centre.<sup>[12][gulp]</sup>

The verdict on the explosions:

> the moment they blow, it's still just a particle effect without any reaction from the kraken, and the kraken just fades away. that's not _visceral_.<sup>[13][visceral]</sup>

![Two close-ups of the Kraken after the second blast. On the left, two neat rings of teeth. On the right, a split skull, broken fangs and a look of profound regret.](stills/kraken.png)

*Act V at 1:03.25 in both cuts. Left: the first working version. Right: v17.*

Gemini put the new code under the heading **VISCERAL DETONATION KINEMATICS**.
It begins by setting eight floats to zero.<sup>[14][kinematics]</sup>

### Anatomy of suffering

| Gemini’s direction | In the code |
| :--- | :--- |
| *“Thin tapered outer-corner saliva wisps (keeps the dark gaping gullet center terrifyingly clear!)”* | Four strings of spit. Each has its own travelling bead.<sup>[15][saliva]</sup> |
| *“Suction mist droplets spiraling hungrily into the gaping throat”* | At most one new droplet per frame. It flies in a straight line.<sup>[16][mist]</sup> |
| *“Staggered oak barrel-stave splinter impulses (cuts cleanly through Act V brass!)”* | Ten bursts of noise start within 110 milliseconds of each bite.<sup>[17][crunch]</sup> |
| *“Chitinous brow line flips V-angry -> ^-agonized scream!”* | The inside end of each eyebrow goes up five pixels. The outside end goes down four.<sup>[18][brows]</sup> |
| *“Wet catchlight + outer glare that extinguishes completely once eyes cloud & roll back!”* | The glare bottoms out at 5%. The cutoff is 4%.<sup>[19][glare]</sup> |
| *“Violent uncoordinated spasming flails after detonations”* | A sine plus a cosine.<sup>[20][flails]</sup> |
| *“HOLD mangled blind-eyed wreck above water”* | The eyes finish rolling back at 63.24 seconds.<sup>[21][eyes]</sup> The head starts sinking at 63.30.<sup>[22][sink]</sup> |
| *“FINAL DESPERATE CLAW”* | The middle element of a three-element array.<sup>[23][claw]</sup> |

**The gore budget:** 100 particles for 28 fang fragments, 14 oak barrel staves, 16 chunks of charred tissue and 42 globs of ink.<sup>[24][debris]</sup>

### Continuity

> *“Permanent crown rupture chunk torn out near top-left after detonation #2!”*

Ten lines later:

> *“Notch eaten out of upper-right skull silhouette”*

The eating is done by `continue;`.<sup>[25][notch]</sup>

### Zero tolerance

| Gemini’s direction | In the code |
| :--- | :--- |
| *“zero jagged sawtooth spikes!”* | Another sine plus a cosine.<sup>[26][swell]</sup> |
| *“zero giraffe spots!”* | The cracks in the skull.<sup>[27][spots]</sup> |
| *“NO hot-dog spine stripe!”* | The highlight on a tentacle.<sup>[28][stripe]</sup> |
| *“no round lightbulb!”* | The core of each gill flame is a seven-sided polygon on top of an orange circle.<sup>[29][seven]</sup> |
| *“zero flat edge!”* | In v10 the polygon got an eighth point.<sup>[30][eight]</sup> |

### Workplace safety

> *“crisp upward jolt without smashing into title letters!”*<sup>[31][jolt]</sup>

It smashed into the title letters.

Claude joined Gemini on v10. They gave `HELLO BEASTIE!` a solid
underside. As the letters fade, the ceiling lifts.<sup>[32][ceiling]</sup>

Claude slowed the collapse in v12.<sup>[33][collapse]</sup> By the time the last tentacle
goes under, the ship in the first version has been sailing into the sunset
for nearly five seconds.

## Act VI

> *“Legendary Pure Horizontal Anamorphic Emerald Horizon Flare during the Green Flash!”*

Two circles and two lines.<sup>[34][flash]</sup>

![The Black Pearl against the green flash at sunset](stills/sunset.png)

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
[v9]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp "Gemini’s C++ source at v9"
[compass]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L1361-L1369 "Where the compass points"
[paste]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L827-L969 "How the foam moves"
[feedback]: https://github.com/ojura/pirates-show/commit/caa6fc8df47184d1050ca18e810a667cbd00c9b1 "The first review of the storm"
[menace]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L1389-L1749 "Seven uses of “menacing”"
[ball]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L3748-L3795 "How the cannonball follows the ships"
[first]: https://github.com/ojura/pirates-show/tree/first-working "First working version"
[teeth]: https://github.com/ojura/pirates-show/blob/first-working/pirates_show.cpp#L962-L973 "The two rings of teeth"
[bite]: https://github.com/ojura/pirates-show/commit/859e61b870892f63cd3c33642bfb63956171963a "The Kraken learns to bite"
[bites]: https://github.com/ojura/pirates-show/blob/v9/gen_audio.py#L501-L504 "Stereo placement of the bites"
[gulp]: https://github.com/ojura/pirates-show/blob/v9/gen_audio.py#L264-L292 "The two stages of the gulp"
[visceral]: https://github.com/ojura/pirates-show/commit/3072c0ba8267a977ee371b132dd0964282b917d6 "The request for a more visceral explosion"
[kinematics]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L3976-L3978 "Visceral detonation kinematics"
[saliva]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L2726-L2746 "The four strands of saliva"
[mist]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L4074-L4083 "Droplet velocity"
[crunch]: https://github.com/ojura/pirates-show/blob/v9/gen_audio.py#L240-L250 "How the barrel splinters sound"
[brows]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L2883-L2892 "Eyebrow movement"
[glare]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L2873-L2881 "Glare intensity and cutoff"
[flails]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L2235-L2239 "Tentacle spasms"
[eyes]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L4017 "Eye roll timing"
[sink]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L4023-L4026 "The head starts to sink"
[claw]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L4035-L4039 "Timing of the last claw"
[debris]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L4186-L4219 "Debris from the two explosions"
[notch]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L2486-L2499 "The missing piece of skull"
[swell]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L2379-L2381 "The waterline"
[spots]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L2534-L2540 "Glowing fractures"
[stripe]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L2283-L2288 "The highlight along the outer edge"
[seven]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L2585-L2640 "The seven vertices in v9"
[eight]: https://github.com/ojura/pirates-show/blob/v10/pirates_show.cpp#L2675-L2686 "The eight vertices in v10"
[jolt]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L4008 "Recoil in v9"
[ceiling]: https://github.com/ojura/pirates-show/blob/v10/pirates_show.cpp#L4101-L4112 "The title limits the recoil in v10"
[collapse]: https://github.com/ojura/pirates-show/commit/9aa58512e4a1b4ebedb51ef2ed61155b4957f9bf "The slower collapse in v12"
[flash]: https://github.com/ojura/pirates-show/blob/v9/pirates_show.cpp#L4593-L4600 "The green flash"
