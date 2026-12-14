#!/usr/bin/env python3
"""Paradee-Hokkien: CPU inference example (ONNX Runtime only).

Usage:
    python inference.py "你阿母煮的菜真好食" --out out.wav
    python inference.py "汝食飽未？" --voice 1 --model paradee_hk_mv3_int8.onnx

Text: Hanzi (Singapore Hokkien colloquial). The G2P (hokkien_g2p.py + the
MoE Minnan lexicon in lexicon/) converts Hanzi -> POJ -> IPA + citation-tone
tokens (tone emitted BEFORE the nucleus), matching how the model was trained.
Voices (MV3): 0 = hk_ref (native ref speaker), 1 = hk_design_f, 2 = hk_design_m.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf

HERE = Path(__file__).resolve().parent


def load_g2p():
    sys.path.insert(0, str(HERE))
    from hokkien_g2p import HokkienG2P

    return HokkienG2P()


def synth(text: str, model_path: str, voice: int = 0, speed: float = 1.0) -> np.ndarray:
    vocab = json.loads((HERE / "config_hokkien.json").read_text(encoding="utf-8"))["vocab"]
    g2p = load_g2p()
    ipa, unk = g2p.g2p(text)
    if ipa is None:
        raise ValueError(f"unknown character in input: {unk}")
    ids = [0] + [vocab[c] for c in ipa if c in vocab] + [0]
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(HERE / model_path), sess_options=so,
                                providers=["CPUExecutionProvider"])
    feeds = {"input_ids": np.array([ids], dtype=np.int64),
             "speed": np.array([float(speed)], dtype=np.float32)}
    if "voice" in [i.name for i in sess.get_inputs()]:
        feeds["voice"] = np.array([int(voice)], dtype=np.int64)
    wav = sess.run(None, feeds)[0]
    return np.asarray(wav).reshape(-1).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("--model", default="paradee_hk_single_int8.onnx")
    ap.add_argument("--voice", type=int, default=0)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--out", default="out.wav")
    a = ap.parse_args()
    wav = synth(a.text, a.model, a.voice, a.speed)
    sf.write(a.out, wav, 24000, subtype="PCM_16")
    print(f"wrote {a.out}: {len(wav)/24000:.2f} s")


if __name__ == "__main__":
    main()
