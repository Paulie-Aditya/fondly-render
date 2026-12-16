"""Procedural soft-piano music bed: original, royalty-free, generated per film.

A gentle arpeggiated piano over a warm pad and bass, with a simple reverb.
Everything is synthesised with numpy, so there is nothing to license.
"""
import numpy as np
from scipy.signal import fftconvolve

SR = 24000

NOTE = {"C": 0, "C#": 1, "D": 2, "D#": 3, "E": 4, "F": 5, "F#": 6, "G": 7, "G#": 8, "A": 9, "A#": 10, "B": 11}


def midi_hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def chord(root, quality):
    r = 48 + NOTE[root]  # around C3
    if quality == "m":
        return [r, r + 3, r + 7]
    if quality == "maj7":
        return [r, r + 4, r + 7, r + 11]
    if quality == "m7":
        return [r, r + 3, r + 7, r + 10]
    if quality == "sus2":
        return [r, r + 2, r + 7]
    return [r, r + 4, r + 7]


PROGRESSIONS = {
    # tender: vi - IV - I - V in C
    "tender": [("A", "m7"), ("F", "maj7"), ("C", ""), ("G", "sus2")],
    # bright: I - V - vi - IV in D
    "bright": [("D", ""), ("A", ""), ("B", "m7"), ("G", "maj7")],
}


def piano_note(freq, dur, vel=0.6, rng=None):
    n = int(dur * SR)
    t = np.arange(n) / SR
    out = np.zeros(n, dtype=np.float32)
    detune = 1.0 + (rng.uniform(-0.0006, 0.0006) if rng is not None else 0)
    for k in range(1, 7):
        f = freq * k * (1 + 0.0004 * k * k) * detune
        if f > SR / 2.2:
            break
        amp = vel / (k ** 1.6)
        tau = 1.6 / (k ** 0.6)
        out += (amp * np.sin(2 * np.pi * f * t) * np.exp(-t / tau)).astype(np.float32)
    att = min(n, int(0.006 * SR))
    out[:att] *= np.linspace(0, 1, att, dtype=np.float32)
    # gentle hammer softness: lowpass-ish by averaging
    return out


def pad(freqs, dur, level=0.05):
    n = int(dur * SR)
    t = np.arange(n) / SR
    out = np.zeros(n, dtype=np.float32)
    for f in freqs:
        for d in (0.997, 1.0, 1.003):
            out += np.sin(2 * np.pi * f * d * t + np.random.uniform(0, 6.28)).astype(np.float32)
    out *= level / (len(freqs) * 3)
    a = int(min(1.2, dur / 3) * SR)
    env = np.ones(n, dtype=np.float32)
    env[:a] = np.linspace(0, 1, a)
    env[-a:] = np.linspace(1, 0, a)
    return out * env


def reverb(x, seconds=2.2, wet=0.28, seed=3):
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    ir = rng.standard_normal(n).astype(np.float32) * np.exp(-t / (seconds / 5)).astype(np.float32)
    # darken the tail
    ir = np.convolve(ir, np.ones(6, dtype=np.float32) / 6, mode="same")
    ir /= np.sqrt(np.sum(ir ** 2)) + 1e-9
    w = fftconvolve(x, ir)[: len(x)].astype(np.float32)
    return (1 - wet) * x + wet * w


def make_bed(duration, mood="tender", bpm=None, seed=7):
    """Return float32 mono music of `duration` seconds at 24 kHz."""
    rng = np.random.default_rng(seed)
    prog = PROGRESSIONS.get(mood, PROGRESSIONS["tender"])
    bpm = bpm or (70 if mood == "tender" else 92)
    beat = 60.0 / bpm
    bar = beat * 4
    total = int((duration + 3) * SR)
    out = np.zeros(total, dtype=np.float32)

    def add(sig, start):
        i = max(0, int(start * SR))
        if i >= total:
            return
        j = min(total, i + len(sig))
        out[i:j] += sig[: j - i]

    pattern = [0, 2, 1, 3, 2, 1, 3, 2]  # index into chord tones (wrapping up an octave)
    t = 0.0
    ci = 0
    while t < duration + 2:
        root, q = prog[ci % len(prog)]
        tones = chord(root, q)
        bars_per_chord = 2 if mood == "tender" else 1
        for b in range(bars_per_chord):
            bar_start = t + b * bar
            # bass
            add(piano_note(midi_hz(tones[0] - 12), bar * 1.2, vel=0.42, rng=rng), bar_start)
            # arpeggio in eighths, right hand an octave up
            for e in range(8):
                idx = pattern[e]
                m = tones[idx % len(tones)] + 12 + (12 if idx >= len(tones) else 0)
                vel = 0.22 + 0.08 * (e % 4 == 0) + rng.uniform(-0.03, 0.03)
                start = bar_start + e * beat / 2 + rng.uniform(-0.008, 0.008)
                add(piano_note(midi_hz(m), beat * 3, vel=vel, rng=rng), start)
            # occasional melody note on beat 1 of odd bars
            if (ci + b) % 2 == 0:
                m = tones[-1] + 24
                add(piano_note(midi_hz(m), bar * 1.5, vel=0.18, rng=rng), bar_start + beat * 2)
        add(pad([midi_hz(x) for x in tones], bar * bars_per_chord + 0.8), t)
        t += bar * bars_per_chord
        ci += 1

    out = reverb(out)
    out = out[: int(duration * SR)]
    # fades
    fi, fo = int(1.5 * SR), int(3.0 * SR)
    out[:fi] *= np.linspace(0, 1, fi, dtype=np.float32)
    out[-fo:] *= np.linspace(1, 0, fo, dtype=np.float32)
    peak = np.max(np.abs(out)) + 1e-9
    return (out / peak * 0.8).astype(np.float32)


if __name__ == "__main__":
    import soundfile as sf

    sf.write("bed_tender.wav", make_bed(30, "tender"), SR)
    sf.write("bed_bright.wav", make_bed(30, "bright"), SR)
    print("wrote bed_tender.wav, bed_bright.wav")
