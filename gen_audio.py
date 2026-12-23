#!/usr/bin/env python3
"""
Procedural Orchestral & SFX Soundtrack Generator
Theme: Pirates of the Caribbean (12/8 D-Minor Swashbuckler Score)
Duration: tl::END from pirates_show.cpp, Stereo 44100 Hz 16-bit WAV
100% synthesized from math + NumPy/SciPy DSP.
"""
import numpy as np
from scipy import signal
import re
import wave
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

class tl:
    """The show timeline, read from `namespace tl` in pirates_show.cpp."""

_src = re.search(r"namespace tl \{(.*?)\n\}", (HERE / "pirates_show.cpp").read_text(), re.S).group(1)
for _name, _arr, _val in re.findall(r"constexpr float (\w+)(\[\d+\])? = ([^;]+);", _src):
    _nums = [float(x) for x in re.findall(r"[\d.]+(?=f)", _val)]
    setattr(tl, _name, _nums if _arr else _nums[0])

t_start = time.time()
SR = 44100
DUR = tl.END
N = int(SR * DUR)

bus_orch = np.zeros((N, 2), dtype=np.float64)
bus_perc = np.zeros((N, 2), dtype=np.float64)
bus_sfx  = np.zeros((N, 2), dtype=np.float64)

rng = np.random.default_rng(1717)

def note_hz(midi):
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))

def add_stereo(bus, t0, sig_l, sig_r=None, gain=1.0, pan=0.0):
    i0 = int(t0 * SR)
    if sig_r is None:
        l_gain = gain * np.cos((pan + 1.0) * np.pi / 4.0)
        r_gain = gain * np.sin((pan + 1.0) * np.pi / 4.0)
        sig_l_out = sig_l * l_gain
        sig_r_out = sig_l * r_gain
    else:
        sig_l_out = sig_l * gain
        sig_r_out = sig_r * gain
    length = len(sig_l_out)
    if i0 >= N or i0 + length <= 0:
        return
    s0 = max(0, -i0)
    d0 = max(0, i0)
    cnt = min(length - s0, N - d0)
    bus[d0:d0+cnt, 0] += sig_l_out[s0:s0+cnt]
    bus[d0:d0+cnt, 1] += sig_r_out[s0:s0+cnt]

def lowpass(x, cutoff, order=3):
    nyq = SR * 0.5
    c = np.clip(cutoff / nyq, 0.001, 0.99)
    b, a = signal.butter(order, c, btype='low')
    return signal.lfilter(b, a, x)

def bandpass(x, low, high, order=2):
    nyq = SR * 0.5
    b, a = signal.butter(order, [np.clip(low/nyq, 0.001, 0.98), np.clip(high/nyq, 0.002, 0.99)], btype='band')
    return signal.lfilter(b, a, x)

def highpass(x, cutoff, order=2):
    nyq = SR * 0.5
    b, a = signal.butter(order, np.clip(cutoff/nyq, 0.001, 0.99), btype='high')
    return signal.lfilter(b, a, x)

def rich_wave(freq, dur, detunes=(-0.006, 0.0, 0.0065), harmonics=9, vibrato_hz=5.2, vibrato_depth=0.004):
    n = int(dur * SR)
    if n <= 1:
        return np.zeros(1)
    t = np.arange(n) / SR
    vib = 1.0 + vibrato_depth * np.sin(2 * np.pi * vibrato_hz * t) * np.clip(t / 0.25, 0, 1)
    out = np.zeros(n, dtype=np.float64)
    for d in detunes:
        f = freq * (1.0 + d)
        phase = 2 * np.pi * f * np.cumsum(vib) / SR
        w = np.zeros(n)
        max_h = min(harmonics, int(14000 / max(f, 20)))
        for h in range(1, max_h + 1):
            w += (1.0 / (h ** 1.05)) * np.sin(h * phase)
        out += w
    return out / max(len(detunes), 1)

def adsr(n, a=0.03, d=0.1, s=0.75, r=0.15):
    na = max(1, int(a * SR))
    nd = max(1, int(d * SR))
    nr = max(1, int(r * SR))
    env = np.ones(n, dtype=np.float64) * s
    if na < n:
        env[:na] = np.linspace(0, 1.0, na)
    if na + nd < n:
        env[na:na+nd] = np.linspace(1.0, s, nd)
    elif na < n:
        env[na:] = np.linspace(1.0, s, n - na)
    if nr < n:
        env[-nr:] *= np.linspace(1.0, 0.0, nr)
    else:
        env *= np.linspace(1.0, 0.0, n)
    return env

def synth_brass(midi, dur, vel=0.8):
    f = note_hz(midi)
    raw = rich_wave(f, dur + 0.18, detunes=(-0.005, -0.0018, 0.002, 0.0055), harmonics=11, vibrato_hz=5.0, vibrato_depth=0.004)
    bright = lowpass(raw, min(4200, f * 7.5), order=2)
    warm   = lowpass(raw, min(1400, f * 3.0), order=3)
    t = np.arange(len(raw)) / SR
    bite_env = np.exp(-t / 0.14) * 0.75 + 0.25
    sig = bright * bite_env + warm * (1.0 - bite_env * 0.4)
    env = adsr(len(raw), a=0.035, d=0.09, s=0.78, r=0.16)
    return sig * env * vel * 0.42

def synth_strings(midi, dur, vel=0.6, spiccato=False):
    f = note_hz(midi)
    if spiccato:
        raw = rich_wave(f, dur + 0.06, detunes=(-0.004, 0.0, 0.0045), harmonics=8, vibrato_hz=0.0, vibrato_depth=0.0)
        sig = lowpass(raw, min(2800, f * 6.0), order=2)
        env = adsr(len(raw), a=0.008, d=0.05, s=0.35, r=0.05)
        return sig * env * vel * 0.40
    else:
        raw = rich_wave(f, dur + 0.35, detunes=(-0.009, -0.003, 0.0035, 0.0085), harmonics=8, vibrato_hz=5.6, vibrato_depth=0.006)
        sig = lowpass(raw, min(2600, f * 5.0), order=2)
        env = adsr(len(raw), a=0.18, d=0.2, s=0.82, r=0.32)
        return sig * env * vel * 0.32

def synth_organ_choir(midi, dur, vel=0.5):
    f = note_hz(midi)
    n = int((dur + 0.6) * SR)
    t = np.arange(n) / SR
    sig = (np.sin(2*np.pi*f*t) * 0.55 +
           np.sin(2*np.pi*f*2*t) * 0.28 +
           np.sin(2*np.pi*f*3*t) * 0.14 +
           np.sin(2*np.pi*f*0.5*t) * 0.35)
    sig *= (1.0 + 0.08 * np.sin(2*np.pi*2.2*t))
    sig = lowpass(sig, 1100, order=2)
    env = adsr(n, a=0.45, d=0.3, s=0.85, r=0.55)
    return sig * env * vel * 0.35

def synth_bell_harpsi(midi, dur, vel=0.6):
    f = note_hz(midi)
    n = int((dur + 0.7) * SR)
    t = np.arange(n) / SR
    sig = (np.sin(2*np.pi*f*t) * np.exp(-t*2.8) +
           0.55 * np.sin(2*np.pi*f*2.0*t) * np.exp(-t*4.0) +
           0.32 * np.sin(2*np.pi*f*2.756*t) * np.exp(-t*5.5) +
           0.18 * np.sin(2*np.pi*f*5.404*t) * np.exp(-t*8.5))
    env = np.minimum(1.0, t / 0.004)
    return sig * env * vel * 0.30

def synth_timpani(midi=38, vel=1.0):
    f0 = note_hz(midi)
    n = int(1.4 * SR)
    t = np.arange(n) / SR
    freq_env = f0 * (1.0 + 0.45 * np.exp(-t * 28.0))
    phase = 2 * np.pi * np.cumsum(freq_env) / SR
    body = np.sin(phase) * np.exp(-t * 3.2) + 0.35 * np.sin(1.5 * phase) * np.exp(-t * 6.5)
    click = lowpass(rng.standard_normal(n), 700, 2) * np.exp(-t * 45.0) * 0.55
    return (body + click) * vel * 0.72

def synth_war_drum(vel=0.9):
    n = int(0.65 * SR)
    t = np.arange(n) / SR
    freq_env = 58.0 * (1.0 + 0.9 * np.exp(-t * 32.0))
    phase = 2 * np.pi * np.cumsum(freq_env) / SR
    sub = np.sin(phase) * np.exp(-t * 6.5)
    slap = bandpass(rng.standard_normal(n), 180, 1400, 2) * np.exp(-t * 24.0) * 0.55
    return (sub + slap) * vel * 0.65

def synth_snare(vel=0.5):
    n = int(0.28 * SR)
    t = np.arange(n) / SR
    noise = bandpass(rng.standard_normal(n), 900, 6500, 2) * np.exp(-t * 22.0)
    tone = np.sin(2 * np.pi * 195.0 * t) * np.exp(-t * 30.0) * 0.45
    return (noise * 0.75 + tone) * vel * 0.35

def synth_cymbal(dur=2.4, vel=0.45):
    n = int(dur * SR)
    t = np.arange(n) / SR
    noise = highpass(rng.standard_normal(n), 3200, 2)
    metal = np.sin(2*np.pi*3910*t) * np.sin(2*np.pi*5420*t) * 0.2
    sig = (noise + metal) * np.exp(-t * (2.6 / dur)) * np.minimum(1.0, t / 0.015)
    return sig * vel * 0.25

def sfx_cannon(vel=1.0):
    n = int(2.6 * SR)
    t = np.arange(n) / SR
    f_sub = 95.0 * np.exp(-t * 8.0) + 28.0
    sub = np.sin(2 * np.pi * np.cumsum(f_sub) / SR) * np.exp(-t * 2.8)
    blast = lowpass(rng.standard_normal(n), 600, 2) * np.exp(-t * 3.8)
    crack = bandpass(rng.standard_normal(n), 800, 4500, 2) * np.exp(-t * 16.0) * 0.85
    rumble = lowpass(rng.standard_normal(n), 160, 2) * np.exp(-t * 1.4) * 0.7
    sig = np.tanh((sub * 1.3 + blast * 1.4 + crack + rumble) * 1.3)
    return sig * vel * 0.85

def sfx_thunder(dur=4.5, vel=0.95):
    n = int(dur * SR)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n)
    crack = highpass(noise, 700, 2) * np.exp(-t * 18.0) * 0.9
    roll_env = (np.exp(-t * 0.9) * (0.65 + 0.35 * np.sin(2*np.pi*1.3*t + 0.5) * np.exp(-t*0.5))
                + 0.5 * np.exp(-((t - 0.65)/0.35)**2)
                + 0.35 * np.exp(-((t - 1.55)/0.55)**2))
    roll = lowpass(noise, 190, 3) * roll_env * 2.4
    mid  = bandpass(noise, 180, 750, 2) * np.exp(-t * 2.2) * 0.85
    sig = np.tanh((crack + roll + mid) * 1.1)
    return sig * vel * 0.75

def sfx_sword_clash(vel=0.65):
    n = int(0.85 * SR)
    t = np.arange(n) / SR
    freqs = [1680, 2415, 3890, 5120, 6730]
    ring = sum(np.sin(2*np.pi*f*t) * np.exp(-t*(4.5 + i*1.8)) / (i+1) for i, f in enumerate(freqs))
    spark = highpass(rng.standard_normal(n), 2800, 2) * np.exp(-t * 32.0) * 0.7
    return (ring * 0.55 + spark) * vel * 0.55

def sfx_kraken_roar(dur=4.2, vel=1.0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    f_base = 72.0 - 34.0 * (t / dur) ** 0.7 + 7.0 * np.sin(2*np.pi*6.5*t)
    ph = 2 * np.pi * np.cumsum(f_base) / SR
    growl = np.tanh(2.5 * (np.sin(ph) + 0.6*np.sin(2*ph) + 0.45*np.sin(3*ph) + 0.3*np.sin(4.1*ph)))
    noise = bandpass(rng.standard_normal(n), 140, 1600, 2)
    gurgle = noise * (0.5 + 0.5 * np.sin(2*np.pi*19.0*t + 3.0*np.sin(2*np.pi*3.0*t)))
    env = np.sin(np.pi * np.clip(t / dur, 0, 1)) ** 0.65 * np.exp(-t * 0.25)
    sig = lowpass(growl * 0.8 + gurgle * 0.65, 950, 2) * env
    return np.tanh(sig * 1.6) * vel * 0.90

def sfx_kraken_chomp(vel=1.0, seed=101):
    """Visceral wet jaw-snap + wooden rum-barrel splinter crunch + chitin fang clack."""
    local_rng = np.random.default_rng(seed)
    dur = 0.28
    n = int(dur * SR)
    t = np.arange(n) / SR

    # 1) Meaty jaw-slam sub thud (140 Hz -> 36 Hz)
    f_thud = 36.0 + 104.0 * np.exp(-t * 30.0)
    thud = np.sin(2.0 * np.pi * np.cumsum(f_thud) / SR) * np.exp(-t * 20.0)
    thud *= np.minimum(1.0, t / 0.004)

    # 2) Crisp chitin/fang bite clack (upper mid bone snap right on closure)
    fang_ring = (np.sin(2.0 * np.pi * 1720.0 * t) * 0.6
                 + np.sin(2.0 * np.pi * 2840.0 * t) * 0.45
                 + np.sin(2.0 * np.pi * 4120.0 * t) * 0.30) * np.exp(-t * 70.0)
    fang_ring *= np.minimum(1.0, t / 0.0015)

    # 3) Staggered oak barrel-stave splinter impulses (cuts cleanly through Act V brass!)
    impulses = np.zeros(n, dtype=np.float64)
    burst_times = np.sort(local_rng.uniform(0.0, 0.11, 10))
    for k, bt in enumerate(burst_times):
        idx = int(bt * SR)
        if idx < n:
            amp = (0.75 + 0.55 * local_rng.random()) * np.exp(-bt * 11.0)
            w_len = min(int(0.018 * SR), n - idx)
            tw = np.arange(w_len) / SR
            impulses[idx:idx+w_len] += local_rng.standard_normal(w_len) * amp * np.exp(-tw * 180.0)
    crunch = bandpass(impulses, 820, 3800, 2) * 1.45

    # 4) Sloppy wet squelch (mid-high slap sweeping down into bubbly mid-low cavity)
    wn = local_rng.standard_normal(n)
    wet_hi = bandpass(wn, 1050, 3200, 2) * np.minimum(1.0, t / 0.006) * np.exp(-t * 28.0)
    wet_lo = bandpass(wn, 260, 920, 2) * np.minimum(1.0, t / 0.018) * np.exp(-np.maximum(0.0, t - 0.025) * 16.0)
    bubble_am = 0.40 + 0.60 * (np.sin(2.0 * np.pi * 36.0 * t + 1.8 * np.sin(2.0 * np.pi * 9.0 * t)) ** 2)
    squelch = (wet_hi * 0.85 + wet_lo * 1.15) * bubble_am

    # Smooth tail fade to avoid any click
    fade = np.minimum(1.0, (dur - t) / 0.03)
    sig = (thud * 1.15 + fang_ring * 0.42 + crunch * 1.25 + squelch * 0.95) * fade
    return np.tanh(sig * 1.45) * vel * 0.88

def sfx_kraken_gulp(vel=1.0, seed=202):
    """Two-stage wet throat swallow/gulp dropping in pitch right into a pressurized pre-boom hiss."""
    local_rng = np.random.default_rng(seed)
    dur = 0.24
    n = int(dur * SR)
    t = np.arange(n) / SR

    # 1) Resonant wet gullet pitch drop (two-stage glug-GULP contour)
    f_glug = 56.0 + 225.0 * np.exp(-t * 17.5) + 42.0 * np.sin(2.0 * np.pi * 16.0 * t) * np.exp(-t * 9.0)
    ph = 2.0 * np.pi * np.cumsum(f_glug) / SR
    body = np.tanh(1.8 * (np.sin(ph) + 0.55 * np.sin(2.0 * ph) + 0.25 * np.sin(3.0 * ph)))
    gulp_env = np.minimum(1.0, t / 0.012) * (0.45 + 0.55 * np.sin(np.pi * np.clip(t / 0.19, 0.0, 1.0)) ** 0.7)
    gulp_env *= (1.0 - 0.55 * np.exp(-((t - 0.072) / 0.016) ** 2))  # distinct swallow dip!
    gulp_env *= np.clip((dur - t) / 0.025, 0.0, 1.0)

    # 2) Liquid slosh shifting downward from oral cavity to stomach
    wn = local_rng.standard_normal(n)
    x_fade = np.clip(t / 0.16, 0.0, 1.0)
    slosh_hi = bandpass(wn, 620, 1850, 2) * (1.0 - x_fade)
    slosh_lo = bandpass(wn, 160, 620, 2) * (0.35 + 0.65 * x_fade)
    slosh_mod = 0.35 + 0.65 * np.abs(np.sin(2.0 * np.pi * 21.0 * t))
    slosh = (slosh_hi * 0.90 + slosh_lo * 1.35) * slosh_mod * gulp_env

    # 3) Brief rising pressurized choke/fuse sizzle leading directly into the 62.50s detonation
    sizzle = bandpass(wn, 2000, 5600, 2) * (np.clip((t - 0.06) / 0.16, 0.0, 1.0) ** 2) * 0.55
    sizzle *= np.clip((dur - t) / 0.010, 0.0, 1.0)

    sig = (body * gulp_env * 0.95 + slosh * 1.05 + sizzle)
    return np.tanh(sig * 1.35) * vel * 0.86

def sfx_splash(vel=0.6):
    n = int(1.3 * SR)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n)
    whoosh = bandpass(noise, 450, 3800, 2) * (np.minimum(1.0, t/0.05) * np.exp(-t*3.2))
    thump  = lowpass(noise, 220, 2) * np.exp(-t*8.0) * 0.9
    return (whoosh + thump) * vel * 0.5

def sfx_magic_shimmer(dur=2.5, vel=0.55):
    n = int(dur * SR)
    t = np.arange(n) / SR
    sig = np.zeros(n)
    for f in [587.3, 880.0, 1174.7, 1396.9, 1760.0, 2349.3]:
        sig += np.sin(2*np.pi*f*t + 2.0*np.sin(2*np.pi*3.5*t)) * np.exp(-((t - dur*0.45)/(dur*0.35))**2)
    return sig * vel * 0.14

def sfx_heartbeat(vel=1.0):
    """Lub-dub felt through the water."""
    n = int(0.9 * SR)
    t = np.arange(n) / SR
    def thump(t0, f0, g):
        u = np.maximum(0.0, t - t0)
        ph = 2 * np.pi * np.cumsum(f0 * (1.0 + 0.8 * np.exp(-u * 30.0))) / SR
        return np.sin(ph) * np.exp(-u * 11.0) * np.minimum(1.0, u / 0.006) * g
    sig = thump(0.0, 46.0, 1.0) + thump(0.24, 39.0, 0.72)
    return np.tanh(sig * 1.6) * vel * 0.80

def sfx_kraken_death_groan(dur=4.0, vel=1.0):
    """The roar with the strength gone: pitch sagging, flutter slowing to separate rattles."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    u = t / dur
    f = 64.0 - 38.0 * u ** 0.8 + 3.5 * np.sin(2 * np.pi * 3.1 * t)
    ph = 2 * np.pi * np.cumsum(f) / SR
    growl = np.tanh(2.0 * (np.sin(ph) + 0.6 * np.sin(2 * ph) + 0.4 * np.sin(3 * ph)))
    rattle_ph = 2 * np.pi * np.cumsum(15.0 - 11.0 * u) / SR
    breath = bandpass(rng.standard_normal(n), 160, 1100, 2) * (0.35 + 0.65 * np.sin(rattle_ph) ** 2)
    env = np.minimum(1.0, t / 0.35) * (1.0 - u) ** 0.8
    return np.tanh(lowpass(growl * 0.75 + breath * 0.8, 820, 2) * env * 1.6) * vel * 0.80

def sfx_bubbles(dur=1.0, vel=0.6):
    """Big air pockets breaking the surface."""
    n = int(dur * SR)
    out = np.zeros(n)
    for _ in range(int(16 * dur)):
        i0 = int(rng.uniform(0, 0.8) * n)
        m = min(int(rng.uniform(0.05, 0.13) * SR), n - i0)
        u = np.arange(m) / SR
        f = rng.uniform(110, 330) * (1.0 + 5.0 * u)
        out[i0:i0+m] += np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * np.arange(m) / m) * rng.uniform(0.4, 1.0)
    return np.tanh(out * 0.8) * vel * 0.55

print("Generating ocean & atmosphere...")
t_all = np.arange(N) / SR
noise_l = rng.standard_normal(N)
noise_r = rng.standard_normal(N)
surf_l = lowpass(noise_l, 480, 2)
surf_r = lowpass(noise_r, 520, 2)
wind_l = bandpass(noise_l, 220, 900, 2)
wind_r = bandpass(noise_r, 250, 950, 2)

storm_env = np.ones(N) * 0.35
storm_env += 0.65 * (1.0 / (1.0 + np.exp(-(t_all - 11.0) * 0.8)))
storm_env -= 0.72 * (1.0 / (1.0 + np.exp(-(t_all - (tl.ACT6 - 1.0)) * 0.7)))
storm_env *= np.clip(t_all / 2.0, 0, 1) * np.clip((DUR - t_all) / 3.0, 0, 1)

wave_swell_l = 0.55 + 0.45 * np.sin(2*np.pi*0.14*t_all)
wave_swell_r = 0.55 + 0.45 * np.sin(2*np.pi*0.14*t_all + 1.2)

bus_sfx[:, 0] += surf_l * wave_swell_l * storm_env * 0.24 + wind_l * (storm_env**1.5) * 0.14
bus_sfx[:, 1] += surf_r * wave_swell_r * storm_env * 0.24 + wind_r * (storm_env**1.5) * 0.14

print("Synthesizing orchestral score...")
E = 0.148
B = 6 * E

# ACT 1 (0.0 - 11.5s): Moonlit Overture
add_stereo(bus_orch, 0.3, synth_organ_choir(38, 10.5, vel=0.75), pan=-0.15)
add_stereo(bus_orch, 0.8, synth_organ_choir(50, 9.5, vel=0.55), pan=0.15)
add_stereo(bus_orch, 2.2, synth_strings(57, 7.5, vel=0.45), pan=-0.3)
add_stereo(bus_orch, 4.0, synth_strings(65, 5.5, vel=0.42), pan=0.3)
add_stereo(bus_sfx,  0.5, sfx_thunder(5.0, vel=0.65), pan=-0.25)

compass_notes = [(1.8, 74), (2.7, 77), (3.6, 81), (4.6, 82), (5.5, 81), (6.4, 77), (7.3, 76), (8.2, 74)]
for ct, cm in compass_notes:
    add_stereo(bus_orch, ct, synth_bell_harpsi(cm, 1.4, vel=0.55), pan=np.sin(ct)*0.5)
add_stereo(bus_sfx, 4.2, sfx_magic_shimmer(3.2, vel=0.55), pan=0.0)

t_cur = 7.2
while t_cur < 11.4:
    prog = (t_cur - 7.2) / 4.2
    vel = 0.35 + 0.55 * prog
    for sub, note in [(0, 38), (1, 38), (2, 38), (3, 38), (4, 41), (5, 43)]:
        tt = t_cur + sub * E
        if tt < 11.45:
            add_stereo(bus_orch, tt, synth_strings(note, E*0.85, vel=vel, spiccato=True), pan=-0.2)
            if sub in (0, 3):
                add_stereo(bus_perc, tt, synth_war_drum(vel=vel*0.75), pan=0.1)
    t_cur += B

for k in range(8):
    add_stereo(bus_perc, 10.7 + k*0.095, synth_timpani(38, vel=0.3 + 0.09*k), pan=-0.1)
add_stereo(bus_perc, 11.48, synth_cymbal(2.8, vel=0.65), pan=0.2)

def play_pirate_theme(t_start_sec, bars=16, intensity=1.0, use_brass=True, use_drums=True):
    chords = [
        (38, [50, 53, 57]),
        (34, [46, 50, 53]),
        (36, [48, 52, 55]),
        (38, [50, 53, 57]),
        (34, [46, 50, 53]),
        (41, [53, 57, 60]),
        (36, [48, 52, 55]),
        (38, [50, 53, 57]),
        (38, [50, 53, 57]),
        (43, [55, 58, 62]),
        (38, [50, 53, 57]),
        (33, [45, 49, 52]),
        (34, [46, 50, 53]),
        (41, [53, 57, 60]),
        (43, [55, 58, 61]),
        (38, [50, 53, 57]),
    ]
    melody = [
        (0, 62, 1.5, 0.85), (2, 65, 1.0, 0.80), (3, 69, 2.5, 0.95),
        (6, 70, 1.5, 0.90), (8, 69, 1.0, 0.85), (9, 65, 2.5, 0.90),
        (12, 67, 1.5, 0.88), (14, 64, 1.0, 0.82), (15, 67, 1.5, 0.90), (17, 65, 1.0, 0.82),
        (18, 62, 4.0, 0.95), (22, 60, 1.0, 0.78), (23, 62, 1.0, 0.85),
        (24, 65, 2.0, 0.92), (26, 67, 1.0, 0.85), (27, 69, 2.5, 0.96),
        (30, 72, 2.0, 1.00), (32, 70, 1.0, 0.90), (33, 69, 2.5, 0.92),
        (36, 67, 1.5, 0.90), (38, 69, 1.0, 0.88), (39, 64, 2.5, 0.92),
        (42, 62, 4.5, 0.98),
        (48, 69, 1.5, 0.95), (50, 72, 1.0, 0.92), (51, 74, 2.5, 1.05),
        (54, 77, 2.0, 1.05), (56, 76, 1.0, 0.95), (57, 74, 2.5, 1.00),
        (60, 72, 1.5, 0.95), (62, 69, 1.0, 0.90), (63, 70, 1.5, 0.92), (65, 69, 1.0, 0.88),
        (66, 67, 2.5, 0.95), (69, 64, 2.5, 0.92),
        (72, 70, 2.0, 0.98), (74, 69, 1.0, 0.90), (75, 67, 2.5, 0.95),
        (78, 69, 2.0, 0.98), (80, 65, 1.0, 0.90), (81, 69, 2.5, 0.98),
        (84, 70, 1.5, 0.98), (86, 69, 1.0, 0.92), (87, 67, 1.5, 0.95), (89, 64, 1.0, 0.92),
        (90, 62, 5.5, 1.05),
    ]

    for b_idx in range(bars):
        bt = t_start_sec + b_idx * B
        bass_n, triad = chords[b_idx % len(chords)]
        pattern = [1.0, 0.45, 0.55, 0.9, 0.5, 0.65]
        for sub, pv in enumerate(pattern):
            st = bt + sub * E
            n_play = bass_n if sub not in (4, 5) else bass_n + (7 if sub == 5 else 0)
            add_stereo(bus_orch, st, synth_strings(n_play, E * 0.85, vel=pv * 0.85 * intensity, spiccato=True), pan=-0.25)
        for k, tn in enumerate(triad):
            add_stereo(bus_orch, bt, synth_strings(tn, B * 0.98, vel=0.38 * intensity, spiccato=False), pan=-0.4 + 0.4*k)
        if use_drums:
            add_stereo(bus_perc, bt, synth_timpani(bass_n, vel=0.85 * intensity), pan=-0.15)
            add_stereo(bus_perc, bt + 3*E, synth_war_drum(vel=0.75 * intensity), pan=0.15)
            add_stereo(bus_perc, bt + 2*E, synth_snare(vel=0.45 * intensity), pan=0.25)
            add_stereo(bus_perc, bt + 5*E, synth_snare(vel=0.55 * intensity), pan=0.25)
            if b_idx % 4 == 0:
                add_stereo(bus_perc, bt, synth_cymbal(1.8, vel=0.42 * intensity), pan=-0.3 if (b_idx%8==0) else 0.3)

    for off, midi, d_e, vel in melody:
        if off >= bars * 6:
            break
        mt = t_start_sec + off * E
        md = d_e * E
        if use_brass:
            add_stereo(bus_orch, mt, synth_brass(midi, md, vel=vel * 0.88 * intensity), pan=0.12)
            add_stereo(bus_orch, mt, synth_brass(midi - 12, md, vel=vel * 0.55 * intensity), pan=-0.18)
        add_stereo(bus_orch, mt, synth_strings(midi + 12, md, vel=vel * 0.35 * intensity, spiccato=(d_e <= 1.2)), pan=-0.35)

# ACT 2 (11.5s - 24.5s)
play_pirate_theme(11.5, bars=15, intensity=0.92, use_brass=True, use_drums=True)
add_stereo(bus_sfx, 14.0, sfx_thunder(3.8, vel=0.92), pan=0.35)
add_stereo(bus_sfx, 18.5, sfx_thunder(4.2, vel=1.00), pan=-0.30)
add_stereo(bus_sfx, 22.2, sfx_thunder(3.5, vel=0.88), pan=0.10)

# ACT 3 (24.5s - 36.5s)
add_stereo(bus_orch, 24.6, synth_organ_choir(38, 11.8, vel=0.72), pan=0.0)
add_stereo(bus_orch, 25.0, synth_organ_choir(45, 5.0, vel=0.45), pan=-0.3)
add_stereo(bus_orch, 30.0, synth_organ_choir(46, 6.2, vel=0.65), pan=0.3)

curse_arp = [62, 65, 69, 73, 74, 70, 69, 67, 65, 64, 62, 69, 74, 77, 76, 73, 74, 69, 65, 64, 62, 65, 69, 73]
for idx, midi in enumerate(curse_arp):
    tt = 25.0 + idx * 0.45
    if tt < 35.8:
        add_stereo(bus_orch, tt, synth_bell_harpsi(midi, 1.1, vel=0.62), pan=np.sin(idx*0.9)*0.55)
        if idx % 2 == 0:
            add_stereo(bus_orch, tt, synth_strings(midi - 24, 0.8, vel=0.48, spiccato=False), pan=-0.2)

add_stereo(bus_sfx, 29.8, sfx_magic_shimmer(3.0, vel=0.80), pan=0.0)
add_stereo(bus_perc, 30.0, synth_timpani(38, vel=1.0), pan=0.0)
add_stereo(bus_perc, 30.0, synth_cymbal(2.5, vel=0.55), pan=0.0)

for k in range(10):
    add_stereo(bus_perc, 34.5 + k * 0.19, synth_war_drum(vel=0.4 + 0.06 * k), pan=-0.2 if k%2==0 else 0.2)
add_stereo(bus_perc, 36.4, synth_cymbal(2.5, vel=0.75), pan=0.0)

# ACT 4 (36.5s - 51.5s)
play_pirate_theme(36.5, bars=17, intensity=1.12, use_brass=True, use_drums=True)

cannon_times = [
    (38.0, -0.55, 0.95), (38.35, -0.45, 0.75),
    (40.5,  0.55, 0.95), (40.80,  0.40, 0.70),
    (42.8, -0.50, 1.00), (43.10,  0.45, 0.85),
    (44.6,  0.50, 0.95), (46.2,  -0.55, 1.00),
    (48.0,  0.45, 0.95), (49.5,  -0.30, 1.00),
]
for ct, cpan, cvel in cannon_times:
    add_stereo(bus_sfx, ct, sfx_cannon(vel=cvel), pan=cpan)
    add_stereo(bus_sfx, ct + 0.75, sfx_splash(vel=0.55), pan=-cpan * 0.7)

for st, span in [(44.2, -0.2), (45.1, 0.25), (45.65, -0.15), (46.8, 0.3), (47.35, -0.25), (48.6, 0.1)]:
    add_stereo(bus_sfx, st, sfx_sword_clash(vel=0.70), pan=span)

# ACT 5 (51.5s - tl.ACT6): RELEASE THE KRAKEN!
add_stereo(bus_perc, 51.5, synth_timpani(38, vel=1.0), pan=0.0)
add_stereo(bus_sfx,  51.5, sfx_thunder(4.0, vel=0.95), pan=0.0)
add_stereo(bus_orch, 51.5, synth_organ_choir(38, tl.HIT2 - 51.5, vel=0.85), pan=0.0)
add_stereo(bus_orch, 51.8, synth_organ_choir(39, 6.0, vel=0.50), pan=-0.3)

t_k = 52.0
k_bar = 0
while t_k < tl.HIT2:
    root = [38, 39, 38, 37, 38, 41, 43, 45][k_bar % 8]
    for sub in range(6):
        st = t_k + sub * E
        if st < tl.HIT2:
            add_stereo(bus_orch, st, synth_strings(root, E*0.8, vel=0.95, spiccato=True), pan=-0.2)
            add_stereo(bus_orch, st, synth_strings(root+12, E*0.8, vel=0.65, spiccato=True), pan=0.25)
            if sub in (0, 3):
                add_stereo(bus_perc, st, synth_timpani(root, vel=0.95), pan=-0.1)
                add_stereo(bus_perc, st, synth_war_drum(vel=0.95), pan=0.15)
            else:
                add_stereo(bus_perc, st, synth_snare(vel=0.55), pan=0.2)
    hold = min(E * 3.5, tl.HIT2 - t_k)
    add_stereo(bus_orch, t_k, synth_brass(root + 24, hold, vel=0.95), pan=0.2)
    add_stereo(bus_orch, t_k, synth_brass(root + 19, hold, vel=0.85), pan=-0.2)
    t_k += B
    k_bar += 1

add_stereo(bus_sfx, 54.5, sfx_kraken_roar(4.2, vel=1.00), pan=-0.15)
add_stereo(bus_sfx, 59.8, sfx_kraken_roar(4.0, vel=1.05), pan=0.15)
add_stereo(bus_sfx, 57.5, sfx_thunder(3.5, vel=0.95), pan=-0.35)

# Wet barrel-snatch chomps & throat gulp locked to pirates_show.cpp (61.88s, 62.22s -> 62.50s detonation)
add_stereo(bus_sfx, 61.88, sfx_kraken_chomp(vel=0.72, seed=101), pan=-0.12)
add_stereo(bus_sfx, 62.22, sfx_kraken_chomp(vel=0.82, seed=102), pan=0.06)
add_stereo(bus_sfx, 62.26, sfx_kraken_gulp(vel=0.78, seed=202),  pan=0.00)

add_stereo(bus_sfx, tl.HIT1, sfx_cannon(vel=1.10), pan=-0.25)
add_stereo(bus_sfx, tl.HIT2 - 0.02, sfx_cannon(vel=1.05), pan=0.25)
add_stereo(bus_perc, 62.6, synth_cymbal(3.5, vel=0.90), pan=0.0)

# THE COLLAPSE: near silence, a failing heart, then a dirge Dm - Bb - Gm - C that resolves to F with the sunrise colors
for k, hb in enumerate(tl.HEARTBEAT):
    add_stereo(bus_sfx, hb, sfx_heartbeat(vel=1.0 - 0.15 * k), pan=0.0)
add_stereo(bus_sfx, tl.HEARTBEAT[0] - 0.35, sfx_kraken_death_groan(4.0, vel=0.60), pan=0.08)
add_stereo(bus_sfx, tl.TOPPLE + 0.08, sfx_thunder(4.0, vel=0.70), pan=-0.30)

def swell(sig, a=0.40, b=1.25):
    return sig * np.linspace(a, b, len(sig))

d1, d2, d3, d4 = tl.HEARTBEAT[0], tl.PLUNGE, tl.PLUNGE + 1.7, tl.PLUNGE + 3.0
for t0, t1, bass_n, triad, v in [(d1, d2, 26, [50, 53, 57], 0.55), (d2, d3, 34, [46, 50, 53], 0.95),
                                 (d3, d4, 31, [43, 46, 50], 0.70), (d4, tl.ACT6, 36, [48, 52, 55], 0.80)]:
    dur = t1 - t0
    shape = swell if (t0 == d1 or t0 == d4) else (lambda x: x)
    add_stereo(bus_orch, t0, shape(synth_organ_choir(bass_n + 12, dur, vel=v)), pan=0.0)
    add_stereo(bus_orch, t0, shape(synth_strings(bass_n, dur, vel=v)), pan=-0.1)
    for k, tn in enumerate(triad):
        add_stereo(bus_orch, t0, shape(synth_strings(tn, dur, vel=v * 0.62)), pan=-0.4 + 0.4 * k)
        add_stereo(bus_orch, t0, shape(synth_organ_choir(tn + 12, dur, vel=v * 0.42)), pan=0.4 - 0.4 * k)
# Low brass walks down with the toppling head, faster and faster, into the slam
for frac, end, midi in [(0.0, 0.40, 50), (0.40, 0.68, 48), (0.68, 0.87, 46), (0.87, 1.0, 45)]:
    span = tl.PLUNGE - tl.TOPPLE
    add_stereo(bus_orch, tl.TOPPLE + frac * span, synth_brass(midi, (end - frac) * span, vel=0.62 + 0.38 * end), pan=-0.12)
    add_stereo(bus_orch, tl.TOPPLE + frac * span, synth_brass(midi - 12, (end - frac) * span, vel=0.55 + 0.35 * end), pan=0.12)
for k in range(9):
    add_stereo(bus_perc, tl.PLUNGE - 0.95 + k * 0.105, synth_timpani(33, vel=0.20 + 0.075 * k), pan=-0.1)
add_stereo(bus_perc, tl.PLUNGE, synth_timpani(34, vel=1.0), pan=-0.1)
add_stereo(bus_perc, tl.PLUNGE, synth_war_drum(vel=1.0), pan=0.1)
add_stereo(bus_perc, tl.PLUNGE, synth_cymbal(3.6, vel=0.80), pan=0.15)
add_stereo(bus_orch, tl.PLUNGE, synth_brass(46, 1.5, vel=0.95), pan=-0.15)
add_stereo(bus_orch, tl.PLUNGE, synth_brass(34, 1.5, vel=0.95), pan=0.15)
add_stereo(bus_sfx, tl.PLUNGE, sfx_splash(vel=1.35), pan=0.0)
add_stereo(bus_sfx, tl.PLUNGE + 0.22, sfx_splash(vel=0.80), pan=0.25)

# Arms hit the water one after another (same order as tl::ARM_FALL: bg 0..5, fg left, fg right)
for fall, pan, v in zip(tl.ARM_FALL, [-0.55, -0.35, -0.15, 0.15, 0.35, 0.55, -0.60, 0.65], [0.50, 0.60, 0.50, 0.50, 0.65, 0.50, 0.80, 0.80]):
    add_stereo(bus_sfx, fall + tl.ARM_DROP, sfx_splash(vel=v), pan=pan)
    add_stereo(bus_perc, fall + tl.ARM_DROP, synth_war_drum(vel=v * 0.55), pan=pan)
for k, bt in enumerate(tl.BUBBLES):
    add_stereo(bus_sfx, bt, sfx_bubbles(0.9, vel=0.75 - 0.15 * k), pan=0.1)
add_stereo(bus_sfx, tl.CLAW_GONE - 0.05, sfx_splash(vel=0.50), pan=0.25)

# ACT 6 & 7 (times in seconds after tl.ACT6)
sunset_chords = [
    (0.0, 41, [53, 57, 60, 65], 3.2),
    (3.2, 36, [48, 52, 55, 60], 3.2),
    (6.4, 34, [46, 50, 53, 58], 3.2),
    (9.6, 38, [50, 54, 57, 62], 4.8),
    (14.4, 38, [50, 57, 62],     4.8),
]
for ct, cbass, cnotes, cdur in sunset_chords:
    add_stereo(bus_orch, tl.ACT6 + ct, synth_strings(cbass, cdur, vel=0.68), pan=0.0)
    for idx, cn in enumerate(cnotes):
        add_stereo(bus_orch, tl.ACT6 + ct, synth_strings(cn, cdur, vel=0.45), pan=-0.4 + 0.28*idx)
    if ct < 10.5:
        add_stereo(bus_orch, tl.ACT6 + ct, synth_brass(cnotes[-1], cdur * 0.85, vel=0.62), pan=0.15)
        add_stereo(bus_perc, tl.ACT6 + ct, synth_timpani(cbass, vel=0.65), pan=-0.1)

add_stereo(bus_sfx, tl.ACT6 + 3.3, sfx_magic_shimmer(3.2, vel=0.75), pan=0.0)
add_stereo(bus_perc, tl.ACT6 + 3.5, synth_cymbal(3.2, vel=0.45), pan=0.0)

horizon_mel = [
    (0.5, 69, 1.4, 0.78), (1.9, 72, 1.2, 0.82), (3.2, 76, 2.2, 0.90),
    (5.5, 74, 0.9, 0.82), (6.4, 70, 1.5, 0.80), (7.9, 72, 1.5, 0.82),
    (9.6, 74, 4.2, 0.88),
]
for mt, mm, md, mv in horizon_mel:
    add_stereo(bus_orch, tl.ACT6 + mt, synth_brass(mm, md, vel=mv), pan=0.08)
    add_stereo(bus_orch, tl.ACT6 + mt, synth_bell_harpsi(mm + 12, md * 0.8, vel=0.35), pan=-0.25)

print("Applying stereo orchestral reverb & mastering...")
def apply_reverb(stereo_in, wet=0.30):
    out = stereo_in.copy()
    taps_l = [(int(0.031*SR), 0.36), (int(0.059*SR), 0.28), (int(0.097*SR), 0.22),
              (int(0.151*SR), 0.17), (int(0.227*SR), 0.12), (int(0.331*SR), 0.08)]
    taps_r = [(int(0.037*SR), 0.36), (int(0.067*SR), 0.28), (int(0.109*SR), 0.22),
              (int(0.163*SR), 0.17), (int(0.241*SR), 0.12), (int(0.353*SR), 0.08)]
    rev_l = np.zeros(N, dtype=np.float64)
    rev_r = np.zeros(N, dtype=np.float64)
    src_l = stereo_in[:, 0] * 0.85 + stereo_in[:, 1] * 0.15
    src_r = stereo_in[:, 1] * 0.85 + stereo_in[:, 0] * 0.15
    for d, g in taps_l:
        rev_l[d:] += src_l[:-d] * g
    for d, g in taps_r:
        rev_r[d:] += src_r[:-d] * g
    rev_l = lowpass(rev_l, 3200, 2)
    rev_r = lowpass(rev_r, 3200, 2)
    out[:, 0] += rev_l * wet
    out[:, 1] += rev_r * wet
    return out

mix = apply_reverb(bus_orch * 1.05 + bus_perc * 0.90, wet=0.34) + apply_reverb(bus_sfx * 0.95, wet=0.18)

mix[:, 0] = highpass(mix[:, 0], 26, 2)
mix[:, 1] = highpass(mix[:, 1], 26, 2)

peak_raw = np.max(np.abs(mix))
print(f'peak_raw={peak_raw:.4f}')
if peak_raw > 1e-6:
    mix = mix / (peak_raw * 0.62)
    mix = np.tanh(mix) * 0.91

fade_n = int(2.5 * SR)
mix[-fade_n:, 0] *= np.linspace(1.0, 0.0, fade_n)
mix[-fade_n:, 1] *= np.linspace(1.0, 0.0, fade_n)

pcm = np.clip(mix * 32767.0, -32768, 32767).astype(np.int16)
out_path = str(HERE / "soundtrack.wav")
with wave.open(out_path, "wb") as wf:
    wf.setnchannels(2)
    wf.setsampwidth(2)
    wf.setframerate(SR)
    wf.writeframes(pcm.tobytes())

rms = np.sqrt(np.mean(mix ** 2))
print(f"Soundtrack generated: {out_path} ({DUR:.1f}s, peak={np.max(np.abs(mix)):.3f}, rms={rms:.3f}) in {time.time()-t_start:.2f}s")
