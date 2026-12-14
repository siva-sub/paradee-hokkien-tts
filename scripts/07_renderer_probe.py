#!/usr/bin/env python3
"""Objective renderer probe: measure the buzz / harmonicity that listening caught.

Paradee's paper found UTMOS did NOT catch the difference between its v1.0
(buzzy) and v1.1 (clean) decoders. What did: how much energy sits on multiples
of the pitch vs halfway between them, in 2-4 kHz:

    Kokoro          3.1 dB
    Paradee v1.0     1.3 dB   (buzzy, needed a phase filter)
    Paradee v1.1     3.9 dB   (clean harmonic head, no phase filter)

This script computes that same statistic (plus periodicity, V/UV rate, high-band
energy and spectral flatness) for any set of WAVs, so you can A/B renderers
objectively before running the listening test. Stdlib + numpy only; reads 16-bit
PCM WAV via the `wave` module (Maya 2 output is written as PCM_16).

    python scripts/07_renderer_probe.py --system student=out/student \
        --system maya2=out/maya2 --system kuyil=out/kuyil --out probe.json

Interpretation: higher hnr_2_4k_db and periodicity = cleaner voiced sound;
lower spectral_flatness in voiced frames = less noise-like. Always confirm by ear.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import wave
from pathlib import Path

import numpy as np

SR = 24000
N_FFT = 2048
HOP = 512


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        sr, n, sw = w.getframerate(), w.getnframes(), w.getsampwidth()
        raw = w.readframes(n)
    if sw != 2:
        raise ValueError(f"{path}: only 16-bit PCM supported (got {sw} bytes)")
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if sr != SR:
        # linear resample (only for rough probing; teacher output is already 24k)
        idx = np.arange(0, len(x), sr / SR)
        x = np.interp(idx, np.arange(len(x)), x).astype(np.float32)
    return x


def f0_and_periodicity(x):
    lo, hi = int(SR / 400), int(SR / 60)   # 60-400 Hz
    win = 2 * hi
    w = np.hanning(win).astype(np.float32)
    f0s, periods, vuv = [], [], []
    for s in range(0, max(1, len(x) - win), HOP):
        seg = x[s:s + win] * w
        if len(seg) < win:
            break
        seg = seg - seg.mean()
        ac = np.correlate(seg, seg, mode="full")[len(seg) - 1:]
        best, lag = 0.0, 0
        for l in range(lo, min(hi, len(ac))):
            d = math.sqrt(float(np.dot(seg[:-l], seg[:-l]) * np.dot(seg[l:], seg[l:]))) + 1e-9
            v = ac[l] / d
            if v > best:
                best, lag = v, l
        if best > 0.45 and lag:
            f0s.append(SR / lag)
            periods.append(best)
            vuv.append(1.0)
        else:
            f0s.append(0.0)
            periods.append(best)
            vuv.append(0.0)
    return np.asarray(f0s, np.float32), np.asarray(periods, np.float32), np.asarray(vuv, np.float32)


def harmonic_ratio(x, f0s, vuv):
    """dB of energy on harmonics vs halfway between harmonics, 2-4 kHz."""
    ratios = []
    hf = []
    flat = []
    w = np.hanning(N_FFT).astype(np.float32)
    nfr = min(len(f0s), max(1, (len(x) - N_FFT) // HOP + 1))
    for i in range(nfr):
        f0 = float(f0s[i])
        if not vuv[i] or f0 <= 0:
            continue
        seg = x[i * HOP:i * HOP + N_FFT] * w
        if len(seg) < N_FFT:
            break
        P = np.abs(np.fft.rfft(seg)) ** 2
        freqs = np.fft.rfftfreq(N_FFT, 1 / SR)
        h, between = 0.0, 0.0
        for k in range(1, int(4000 / f0) + 1):
            fh, fb = k * f0, (k + 0.5) * f0
            if not (2000 <= fh <= 4000):
                continue
            mh = (freqs >= fh - 40) & (freqs <= fh + 40)
            mb = (freqs >= fb - 40) & (freqs <= fb + 40)
            if mh.any():
                h += float(P[mh].max())
            if mb.any():
                between += float(P[mb].max())
        if between > 0 and h > 0:
            ratios.append(10 * math.log10(h / between))
        band = (freqs >= 6000) & (freqs <= 11000)
        total = float(P.sum()) + 1e-12
        hf.append(float(P[band].sum()) / total)
        logP = np.log(P + 1e-12)
        flat.append(float(np.exp(logP.mean()) / (P.mean() + 1e-12)))
    return (float(np.mean(ratios)) if ratios else None,
            float(np.mean(hf)) if hf else None,
            float(np.mean(flat)) if flat else None)


def probe_file(path):
    x = read_wav(path)
    f0s, periods, vuv = f0_and_periodicity(x)
    hnr, hf, flat = harmonic_ratio(x, f0s, vuv)
    return {"seconds": round(len(x) / SR, 3),
            "peak": round(float(np.max(np.abs(x))), 4),
            "f0_hz": round(float(np.median(f0s[f0s > 0])), 1) if (f0s > 0).any() else None,
            "periodicity": round(float(periods.mean()), 4),
            "vuv_rate": round(float(vuv.mean()), 4),
            "hnr_2_4k_db": round(hnr, 2) if hnr is not None else None,
            "hf_energy_ratio": round(hf, 6) if hf is not None else None,
            "spectral_flatness": round(flat, 6) if flat is not None else None}


def summarise(rows):
    out = {"n_files": len(rows)}
    for k in ("seconds", "peak", "f0_hz", "periodicity", "vuv_rate",
              "hnr_2_4k_db", "hf_energy_ratio", "spectral_flatness"):
        v = [r[k] for r in rows if r[k] is not None]
        if v:
            out[k] = {"mean": round(statistics.mean(v), 4),
                      "std": round(statistics.pstdev(v), 4)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", action="append", required=True, help="name=directory (repeat)")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--out", default="renderer_probe.json")
    args = ap.parse_args()
    report = {"reference_values_from_paradee": {
        "kokoro_hnr_2_4k_db": 3.1, "paradee_v1_0_db": 1.3,
        "paradee_v1_1_db": 3.9,
        "note": "UTMOS did not catch the 1.0 -> 1.1 difference; this statistic did"},
        "systems": {}}
    for spec in args.system:
        name, d = spec.split("=", 1)
        paths = sorted(Path(d).glob("*.wav"))[: args.limit]
        if not paths:
            print(f"WARNING: no WAVs in {d}", flush=True)
            continue
        rows = [probe_file(p) for p in paths]
        report["systems"][name] = summarise(rows)
        print(f"{name}: {len(rows)} files  hnr={report['systems'][name].get('hnr_2_4k_db')}", flush=True)
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
