#!/usr/bin/env python3
"""GPU version of Paradee's scripts/regen_audio.py (same math, CUDA device).

Paradee re-renders every shard on CPU with a fixed per-sentence seed so the
training corpus is device-canonical: fp32 conv/STFT numerics differ slightly
between CPU and GPU/MPS, and the released ONNX runs on CPU. This script does
the identical re-render on CUDA, with two safeguards that make the result
equivalent for training purposes:

  * common.cpu_source_stft() is applied to the teacher decoder, so the
    harmonic-source STFT (the part that flips sign on the +/-pi branch cut
    between devices) is computed on CPU exactly as in Paradee's recipe;
  * torch.manual_seed(i) per sentence (same seeds as regen_audio.py), so the
    noise excitation is deterministic per sentence within a shard.

All remaining ops are fp32 conv/linear/LSTM, whose CPU-vs-CUDA differences
are ~1e-6 relative -- far below the F0/duration/feature regression targets.
Measured on Modal L4: ~25x RT vs 4.5x RT for the single-process CPU script
on 8 vCPU. Shard ranges (--start/--end) allow parallel Modal workers, each
writing disjoint shard files.

Run from the Paradee training dir (patched common.py / student.py):
    python scripts/11_regen_gpu.py [--start N] [--end N] [--device cuda]

Sets r["audio"] to the re-render, keeps the original in r["audio_mps"], and
flags r["audio_cpu"]=True (device-canonical render) so Paradee's own
regen_audio.py will skip these shards later if run.
"""
from __future__ import annotations

import argparse
import glob
import sys
import time

import torch

sys.path.insert(0, "scripts")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", type=int, default=0, help="first shard index")
    ap.add_argument("--end", type=int, default=10**9, help="last shard index (exclusive)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--teacher-dir", default="data/teacher", help="dir containing shard_*.pt (default: Paradee linked dir)")
    ap.add_argument("--force", action="store_true", help="re-render even if audio_cpu already set")
    args = ap.parse_args()

    from common import cpu_source_stft, load_teacher
    from student import alignment

    DEV = args.device
    pipe, m, _ = load_teacher(device=DEV, fuse=False)
    cpu_source_stft(m.decoder)
    ref = pipe.load_voice("ta_female")
    shards = sorted(glob.glob(f"{args.teacher_dir}/shard_*.pt"))[args.start:args.end]
    print(f"regen_gpu: {len(shards)} shards on {DEV}", flush=True)

    t0 = time.time()
    secs = 0.0
    with torch.no_grad():
        for path in shards:
            rows = torch.load(path, map_location=DEV)
            if rows and rows[0].get("audio_cpu") and not args.force:
                print(f"skip (already canonical): {path}", flush=True)
                continue
            for i, r in enumerate(rows):
                torch.manual_seed(i)
                aln = alignment(r["pred_dur"])
                Fr = aln.shape[1]
                asr = r["t_en"].float().to(DEV)[None] @ aln.to(DEV)
                s = ref[len(r["ids"]) - 3].to(DEV)
                au = m.decoder(asr, r["F0"].to(DEV)[None, :2 * Fr],
                               r["N"].to(DEV)[None, :2 * Fr], s[:, :128]).squeeze()
                if "audio_mps" not in r:
                    r["audio_mps"] = r["audio"]
                r["audio"] = (au.clamp(-1, 1) * 32767).short().cpu()
                r["audio_cpu"] = True
                secs += len(au) / 24000
            for r in rows:  # Paradee shards store CPU tensors; trainers stack before moving to GPU
                for _k, _v in list(r.items()):
                    if torch.is_tensor(_v):
                        r[_k] = _v.cpu()
            torch.save(rows, path + ".tmp")
            import os
            os.replace(path + ".tmp", path)
            print(f"{path} {secs/3600:.2f} h  {time.time()-t0:.0f}s  {secs/(time.time()-t0):.1f}x RT", flush=True)
    print("done")


if __name__ == "__main__":
    main()
