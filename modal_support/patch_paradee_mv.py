#!/usr/bin/env python3
"""Patch Paradee trainers for multi-voice fine-tuning (Paradee 1.2 recipe).

Run AFTER modal_support/patch_paradee.py on a Paradee clone. Idempotent-ish:
each replacement asserts its anchor exists exactly once (or is already patched).

Changes (training/scripts/):
  train_text.py
    * --n-voices / --init-from args (init via student.load_voices: style rows
      beyond the checkpoint's are copied from voice 0)
    * lean() defaults row["voice"]=0 (male shards are physically tagged 1)
    * collate() returns a voice tensor; losses() passes voice= to the student
    * evaluate() passes each held row's voice; TextStudent(n_voices=...)
  train_vhead.py
    * --n-voices arg; VDecoder(n_voices=...)
    * segment()/collate() carry per-row voice; train loop + evaluate pass it
      (VDecoder.load_ckpt already expands the style table from voice 0)

Decoder-A standalone stages (train_decoder.py) are NOT patched: following
Paradee 1.2, multi-voice fine-tuning starts from the finished 1.1 model
(text student + VDecoder trunk/head) and fine-tunes both halves, which is
exactly these two trainers.
"""
from __future__ import annotations

import sys
from pathlib import Path


def sub(path: Path, old: str, new: str, label: str) -> None:
    s = path.read_text(encoding="utf-8")
    if new in s:
        print(f"already patched ({label}): {path.name}")
        return
    assert s.count(old) == 1, f"{label}: anchor not unique/found in {path} (count={s.count(old)})"
    path.write_text(s.replace(old, new), encoding="utf-8")
    print(f"patched {label}: {path.name}")


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    scripts = root / "training" / "scripts"
    tt = scripts / "train_text.py"
    vh = scripts / "train_vhead.py"
    for p in (tt, vh):
        assert p.exists(), f"missing {p}"

    # ---- train_text.py ----
    sub(tt, 'ap.add_argument("--shards", type=int, default=999); ap.add_argument("--tag", default="")',
        'ap.add_argument("--shards", type=int, default=999); ap.add_argument("--tag", default="")\n'
        'ap.add_argument("--init-from", default=""); ap.add_argument("--n-voices", type=int, default=1)',
        "text args")
    sub(tt, 'r.pop("audio_mps", None); r.pop("d", None)',
        'r.pop("audio_mps", None); r.pop("d", None); r.setdefault("voice", 0)', "text lean voice default")
    sub(tt, "return ids, L, dur, ten, aln, F0, N, tm, fm, win, aud, ok",
        'return ids, L, dur, ten, aln, F0, N, tm, fm, win, aud, ok, torch.tensor([int(r.get("voice", 0)) for r in batch], dtype=torch.long)',
        "text collate voice")
    sub(tt, "ids, L, dur, ten, aln, F0, N, tm, fm, win, aud, ok = [x.to(DEV) for x in batch]",
        "ids, L, dur, ten, aln, F0, N, tm, fm, win, aud, ok, voi = [x.to(DEV) for x in batch]", "text losses unpack")
    sub(tt, "pd, pF0, pN, pasr = model(ids, L, aln)",
        "pd, pF0, pN, pasr = model(ids, L, aln, voice=voi)", "text losses voice")
    sub(tt, "model = TextStudent(A.preset).to(DEV)",
        "model = TextStudent(A.preset, n_voices=A.n_voices).to(DEV)", "text n_voices")
    sub(tt, 'step = 0; last = f"{RUN}/last.pt"\nif os.path.exists(last):',
        'step = 0; last = f"{RUN}/last.pt"\n'
        'if A.init_from and not os.path.exists(last):\n'
        '    from student import load_voices\n'
        '    _ck = torch.load(A.init_from, map_location=DEV); load_voices(model, _ck["model"])\n'
        '    print(f"initialised text student from {A.init_from} (style table expanded to {A.n_voices} voices)", flush=True)\n'
        "if os.path.exists(last):", "text init-from")
    sub(tt, "pd, _, _, pasr = model(ids, L)",
        'pd, _, _, pasr = model(ids, L, voice=torch.tensor([int(r.get("voice", 0))], device=DEV))', "text eval voice 1")
    sub(tt, "pd2, pF0, pN, _ = model(ids, L, aln)",
        'pd2, pF0, pN, _ = model(ids, L, aln, voice=torch.tensor([int(r.get("voice", 0))], device=DEV))', "text eval voice 2")

    # ---- train_vhead.py ----
    sub(vh, 'ap.add_argument("--device", default="mps"); ap.add_argument("--shards", type=int, default=8); ap.add_argument("--tag", default="")',
        'ap.add_argument("--device", default="mps"); ap.add_argument("--shards", type=int, default=8); ap.add_argument("--tag", default="")\n'
        'ap.add_argument("--n-voices", type=int, default=1)', "vhead args")
    sub(vh, "au[600 * a:600 * (a + seg)], c0.float()",
        'au[600 * a:600 * (a + seg)], c0.float(), torch.tensor(int(r.get("voice", 0)), dtype=torch.long)', "vhead segment voice")
    sub(vh, "return [torch.stack([t[i] for t in x]).to(DEV) for i in range(5)]",
        "return [torch.stack([t[i] for t in x]).to(DEV) for i in range(6)]", "vhead collate voice")
    sub(vh, "model = VDecoder(head=A.head, dim=A.dim, blocks=A.blocks).to(DEV)",
        "model = VDecoder(head=A.head, dim=A.dim, blocks=A.blocks, n_voices=A.n_voices).to(DEV)", "vhead n_voices")
    sub(vh, "asr, F0, N, au, c0 = collate(random.sample(train, A.bs), A.seg)",
        "asr, F0, N, au, c0, voi = collate(random.sample(train, A.bs), A.seg)", "vhead loop unpack")
    sub(vh, "y = model(asr, F0, N, c0=c0)",
        "y = model(asr, F0, N, c0=c0, voice=voi)", "vhead loop voice")
    # evaluate(): find the model(...) call without anchoring on exact whitespace
    s = vh.read_text(encoding="utf-8")
    if 'voice=torch.tensor([int(r.get("voice", 0))], device=DEV)' not in s:
        needle = "y = model(asr[None].to(DEV), F0[None].to(DEV), N[None].to(DEV))"
        if needle in s:
            s = s.replace(needle, 'y = model(asr[None].to(DEV), F0[None].to(DEV), N[None].to(DEV), voice=torch.tensor([int(r.get("voice", 0))], device=DEV))')
            vh.write_text(s, encoding="utf-8")
            print("patched vhead eval voice: train_vhead.py")
        else:
            print("WARNING: vhead evaluate model() anchor not found; held eval stays voice-0 (female, shard 0) -- acceptable but check")
    print(f"paradee MV patch ok: {root}")


if __name__ == "__main__":
    main()
