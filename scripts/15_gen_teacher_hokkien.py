#!/usr/bin/env python3
"""Paradee `gen_teacher.py` adapted to ragunath-ravi/Kokoro-82M-Tamil.

The Tamil checkpoint is a FULL StyleTTS2 fine-tune of Kokoro-82M with the same
config, the same 178-token IPA vocab and Kokoro-format (510,1,256) voicepacks.
So Paradee's teacher-intermediate dump works almost verbatim: we save the
teacher's OWN durations / F0 / energy / phoneme features / audio, with no
forced aligner and no pseudo-labels.

    python scripts/09_gen_teacher_kokoro_tamil.py \
        --prompts data/prompts/train.jsonl --out-dir data/teacher \
        --voice ta_female --shard-size 500 --device cuda

Then run Paradee's `regen_audio.py` to re-render every waveform on CPU with a
fixed seed (Kokoro's STFT differs slightly between CPU and GPU; the decoder is
trained against the CPU render).

Requires (training-time only): torch, kokoro, phonemizer, espeak-ng,
huggingface_hub. eSpeak NG is GPL-3.0 -- ship a learned G2P at inference
instead (Paradee's 0.76M ONNX G2P recipe), not this script.

Shard rows use Paradee's exact keys: ids, dur, pred_dur, d, t_en, F0, N, audio,
text, ps. A manifest.jsonl records provenance.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

REPO = "hexgrad/Kokoro-82M"
SHARD_DEFAULT = 200

_HK_G2P = None


def hk_to_ipa(text: str, backend=None, corrected: bool = True) -> str:
    """Singapore Hokkien Hanzi -> IPA+tone via scripts/hokkien_g2p.py
    (MoE lexicon + SG exceptions; tone token before nucleus)."""
    global _HK_G2P
    if _HK_G2P is None:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from hokkien_g2p import HokkienG2P

        _HK_G2P = HokkienG2P()
    ipa, _unk = _HK_G2P.g2p(text)
    return ipa or ""


def canonical_stft(model):
    """Port of Paradee common.cpu_source_stft(): compute the harmonic-source
    STFT on CPU so MPS/CUDA matches the CPU render to ~1e-5. Same iSTFTNet."""
    try:
        st = model.decoder.generator.stft
        orig = type(st).transform

        def transform(x):
            mag, ph = orig(st, x.cpu())
            return mag.to(x.device), ph.to(x.device)

        st.transform = transform
        print("applied CPU-canonical STFT patch", flush=True)
    except Exception as e:
        print(f"WARNING: CPU-canonical STFT patch skipped: {e}", flush=True)


def _remap_keys(sub: dict, convert_gv: bool = False) -> dict:
    out = {}
    for k, v in sub.items():
        k2 = k[7:] if k.startswith("module.") else k
        if convert_gv:
            k2 = (k2.replace(".parametrizations.weight.original0", ".weight_g")
                    .replace(".parametrizations.weight.original1", ".weight_v"))
        out[k2] = v
    return out


def load_model(args, dev):
    import torch
    from huggingface_hub import hf_hub_download
    from kokoro import KModel

    cfg = args.config or hf_hub_download(repo_id=args.repo_id, filename="config.json")
    wts = args.model or hf_hub_download(repo_id=args.repo_id, filename="kokoro_tamil_kmodel.pth")
    model = KModel(repo_id=args.repo_id, config=cfg, model=wts)
    # CRITICAL (found via Modal audit, 2026-12-11): this checkpoint was saved
    # with the new parametrization API (`parametrizations.weight.original0/1`,
    # semidark/kokoro fork), while the pip `kokoro` builds its conv modules
    # with legacy weight_norm (`weight_g`/`weight_v`). KModel.__init__ then
    # falls back to load_state_dict(strict=False) and SILENTLY leaves most
    # conv layers at random init -> noise audio with F0 ~= 5 (log-scale junk).
    # Reload every submodule with remapped keys; try the native naming first
    # (fork builds), then the converted g/v naming (pip builds).
    try:
        sd = torch.load(wts, map_location="cpu", weights_only=True)
        for top, sub in sd.items():
            if not hasattr(model, top) or not isinstance(sub, dict):
                continue
            loaded = False
            for convert in (False, True):
                try:
                    getattr(model, top).load_state_dict(_remap_keys(sub, convert), strict=True)
                    loaded = True
                    break
                except Exception:
                    pass
            if loaded:
                print(f"{top}: strict remap load OK", flush=True)
            else:
                getattr(model, top).load_state_dict(_remap_keys(sub, True), strict=False)
                print(f"WARNING: {top} loaded strict=False after g/v remap "
                      "(unmatched InstanceNorm affine params default to 1/0)", flush=True)
    except Exception as e:
        print(f"WARNING: checkpoint remap reload skipped: {e}", flush=True)
    return model.to(dev).eval()


def load_voice(args, dev):
    import torch
    from huggingface_hub import hf_hub_download

    v = args.voice
    if v in ("ta_female", "ta_male", "hk_ref"):
        v = hf_hub_download(repo_id=args.repo_id, filename=f"voices/{v}.pt")
    pack = torch.load(v, map_location=dev, weights_only=True)
    if tuple(pack.shape) != (510, 1, 256):
        raise ValueError(f"expected Kokoro voicepack (510,1,256), got {tuple(pack.shape)}")
    return pack


def make_g2p():
    return None  # HokkienG2P is lazy-loaded inside hk_to_ipa


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompts", required=True, help="jsonl with id + text")
    ap.add_argument("--out-dir", default="data/teacher")
    ap.add_argument("--repo-id", default=REPO)
    ap.add_argument("--config", help="local config.json (else downloaded from HF Hub)")
    ap.add_argument("--model", help="local kokoro_tamil_kmodel.pth (else downloaded)")
    ap.add_argument("--voice", default="ta_female", help="ta_female | ta_male | local .pt")
    ap.add_argument("--shard-size", type=int, default=SHARD_DEFAULT)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-phonemes", type=int, default=400)
    ap.add_argument("--corrected-g2p", action="store_true",
                    help="emit ɭ/ʉ unmerged; requires a teacher re-fine-tuned with n_token=180")
    ap.add_argument("--no-cpu-canonical", action="store_true")
    args = ap.parse_args()

    import torch

    dev = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()
                                       or args.device == "mps") else "cpu")
    model = load_model(args, dev)
    ref = load_voice(args, dev)
    g2p = make_g2p()
    if not args.no_cpu_canonical:
        canonical_stft(model)

    vocab = model.vocab
    rows = [json.loads(l) for l in Path(args.prompts).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        rows = rows[: args.limit]
    out = Path(args.out_dir)
    (out / "shards").mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.jsonl"
    done = set()
    if manifest_path.exists():
        for l in manifest_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                done.add(json.loads(l)["id"])

    @torch.no_grad()
    def run(ps: str):
        ids = torch.LongTensor([[0, *[vocab[c] for c in ps if c in vocab], 0]]).to(dev)
        T = ids.shape[1]
        r = ref[T - 3].to(dev)                      # (1, 256), Kokoro voicepack indexing
        L = torch.full((1,), T, device=dev)
        mask = torch.zeros(1, T, dtype=torch.bool, device=dev)
        bert_dur = model.bert(ids, attention_mask=(~mask).int())
        d_en = model.bert_encoder(bert_dur).transpose(-1, -2)
        s = r[:, 128:]
        d = model.predictor.text_encoder(d_en, s, L, mask)
        x, _ = model.predictor.lstm(d)
        dur = torch.sigmoid(model.predictor.duration_proj(x)).sum(-1)
        pred_dur = torch.round(dur).clamp(min=1).long().squeeze(0)
        idx = torch.repeat_interleave(torch.arange(T, device=dev), pred_dur)
        aln = torch.zeros(T, idx.shape[0], device=dev)
        aln[idx, torch.arange(idx.shape[0], device=dev)] = 1
        aln = aln[None]
        en = d.transpose(-1, -2) @ aln
        F0, Nn = model.predictor.F0Ntrain(en, s)
        t_en = model.text_encoder(ids, L, mask)
        asr = t_en @ aln
        audio = model.decoder(asr, F0, Nn, r[:, :128]).squeeze()
        c = lambda t: t.squeeze(0).cpu()
        return dict(ids=c(ids), dur=c(dur), pred_dur=pred_dur.cpu(), d=c(d).half(),
                    t_en=c(t_en).half(), F0=c(F0), N=c(Nn),
                    audio=(audio.cpu().clamp(-1, 1) * 32767).short())

    t0, secs, shard, buf = time.time(), 0.0, 0, []
    print(f"{len(rows)} prompts, {len(done)} already done", flush=True)
    with manifest_path.open("a", encoding="utf-8") as mf:
        for i, row in enumerate(rows):
            if row["id"] in done:
                continue
            ps = hk_to_ipa(row["text"])
            if not ps or len(ps) > args.max_phonemes:
                print(f"SKIP {row['id']}: {len(ps)} phonemes", flush=True)
                continue
            r = run(ps)
            r["text"], r["ps"] = row["text"], ps
            buf.append(r)
            secs += len(r["audio"]) / 24000
            if len(buf) >= args.shard_size:
                p = out / "shards" / f"shard_{shard:04d}.pt"
                torch.save(buf, p)
                print(f"{p}  {secs/3600:.2f} h audio  {(time.time()-t0)/60:.1f} min", flush=True)
                shard, buf = shard + 1, []
            mf.write(json.dumps({"id": row["id"], "text": row["text"], "ps": ps,
                                 "voice": args.voice, "seconds": len(r["audio"]) / 24000,
                                 "shard": shard}, ensure_ascii=False) + "\n")
            mf.flush()
        if buf:
            p = out / "shards" / f"shard_{shard:04d}.pt"
            torch.save(buf, p)
            print(f"{p}  {secs/3600:.2f} h audio", flush=True)
    print(f"done: {secs/3600:.2f} h, {shard + (1 if buf else 0)} shards, {manifest_path}", flush=True)
    print("NEXT: run Paradee's scripts/regen_audio.py to re-render on CPU with fixed seeds", flush=True)


if __name__ == "__main__":
    main()
