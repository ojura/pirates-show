#!/usr/bin/env python3
"""Synthesizes cannon_sfx.wav, the shot that the space bar fires during the show."""
from pathlib import Path
import numpy as np, wave
from scipy import signal
SR = 44100
rng = np.random.default_rng(42)
n = int(2.2 * SR)
t = np.arange(n) / SR
f_sub = 98.0 * np.exp(-t * 8.0) + 28.0
sub = np.sin(2 * np.pi * np.cumsum(f_sub) / SR) * np.exp(-t * 2.8)
b1, a1 = signal.butter(2, 600 / (SR*0.5), btype='low')
b2, a2 = signal.butter(2, [800/(SR*0.5), 4500/(SR*0.5)], btype='band')
noise = rng.standard_normal(n)
blast = signal.lfilter(b1, a1, noise) * np.exp(-t * 3.8)
crack = signal.lfilter(b2, a2, noise) * np.exp(-t * 16.0) * 0.9
sig = np.tanh((sub * 1.4 + blast * 1.5 + crack) * 1.4) * 0.88
pcm = np.clip(sig * 32767.0, -32768, 32767).astype(np.int16)
stereo = np.column_stack([pcm, pcm])
with wave.open(str(Path(__file__).resolve().parent / "cannon_sfx.wav"), "wb") as wf:
    wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(SR)
    wf.writeframes(stereo.tobytes())
