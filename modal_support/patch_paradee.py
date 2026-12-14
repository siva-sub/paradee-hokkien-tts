#!/usr/bin/env python3
"""Patch a Paradee clone (on the Modal volume) to use Kokoro-82M-Tamil.

Idempotent. Usage (from the Paradee training dir's parent, or anywhere):

    python patch_paradee.py <paradee-checkout-root>

What it changes in <root>/training/scripts/:
  * common.py  SENTS -> 5 Tamil sentences (retroflex / geminate / vowel-length)
  * common.py  load_teacher() -> KModel(ragunath-ravi/Kokoro-82M-Tamil)
               + espeak-ng Tamil G2P (ɭ->l, ʉ->u, matching its training) +
               Kokoro-format voicepack loader. Same return signature
               (pipe, model, items) with pipe.g2p(text)->(ps, None) and
               pipe.load_voice(name)->(510,1,256).
  * every script: "af_heart" -> "ta_female"

After patching, Paradee's scripts/regen_audio.py and train_text.py
--through-decoder both load the Tamil teacher.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

TAMIL_SENTS = (
    "SENTS = [\n"
    ' "வணக்கம், இது தமிழ் கோகோரோ பேச்சுத் தொகுப்பு சோதனை.",\n'
    ' "சென்னையில் நேற்று நாற்பத்தைந்து மில்லிமீட்டர் மழை பதிவானது.",\n'
    ' "அவர்களுடைய மிகப்பெரிய தொழில்நுட்பத் திட்டங்கள் வெற்றிகரமாக நிறைவேற்றப்பட்டன.",\n'
    ' "கழகம், அழகு, வழக்கு, பழம், இளம், அளவு ஆகிய சொற்கள் ள மற்றும் ழ ஒலிகளைச் சோதிக்கின்றன.",\n'
    ' "நீங்கள் இப்போது கட்டுரையைப் படிக்க விரும்புகிறீர்களா, அல்லது பிறகு படிக்கச் சேமித்து வைக்கட்டுமா?",\n'
    "]"
)

LOAD_TEACHER = r'''def load_teacher(device="cpu", voice="ta_female", fuse=True):
    import torch as _t, re as _re
    from huggingface_hub import hf_hub_download as _dl
    from kokoro import KModel as _KM
    from phonemizer.backend import EspeakBackend as _EB
    _cfg = _dl(repo_id="ragunath-ravi/Kokoro-82M-Tamil", filename="config.json")
    _wts = _dl(repo_id="ragunath-ravi/Kokoro-82M-Tamil", filename="kokoro_tamil_kmodel.pth")
    model = _KM(repo_id="ragunath-ravi/Kokoro-82M-Tamil", config=_cfg, model=_wts).to(device).eval()
    _sd = _t.load(_wts, map_location="cpu", weights_only=True)
    def _remap(_s, _conv):
        _o = {}
        for _k, _v in _s.items():
            _k2 = _k[7:] if _k.startswith("module.") else _k
            if _conv:
                _k2 = _k2.replace(".parametrizations.weight.original0", ".weight_g").replace(".parametrizations.weight.original1", ".weight_v")
            _o[_k2] = _v
        return _o
    for _top, _sub in _sd.items():
        if not hasattr(model, _top) or not isinstance(_sub, dict):
            continue
        _ok = False
        for _conv in (False, True):
            try:
                getattr(model, _top).load_state_dict(_remap(_sub, _conv), strict=True); _ok = True; break
            except Exception:
                pass
        if not _ok:
            getattr(model, _top).load_state_dict(_remap(_sub, True), strict=False)
            print(f"WARNING: {_top} loaded strict=False after g/v remap (see scripts/09_gen_teacher_kokoro_tamil.py)")
    _be = _EB(language="ta", preserve_punctuation=True, with_stress=True)
    class _Pipe:
        pass
    pipe = _Pipe()
    pipe.model = model
    def _g2p(text):
        text = text.replace("%", " சதவீதம் ")
        ipa = _be.phonemize([text], strip=True)[0].replace("\n", " ").replace("(en)", " ").replace("(ta)", " ")
        ipa = ipa.replace("\u026d", "l").replace("\u0289", "u")
        return _re.sub(r"\s+", " ", ipa).strip(), None
    pipe.g2p = _g2p
    def _load_voice(v):
        if v in ("ta_female", "ta_male"):
            _p = _dl(repo_id="ragunath-ravi/Kokoro-82M-Tamil", filename=f"voices/{v}.pt")
            return _t.load(_p, map_location=device, weights_only=True)
        return _t.load(v, map_location=device, weights_only=True)
    pipe.load_voice = _load_voice
    pack = pipe.load_voice(voice)
    items = []
    for s in SENTS:
        ps, _ = pipe.g2p(s)
        items.append((ps, pack[len(ps) - 1]))
    if fuse:
        for _, m in model.named_modules():
            try: remove_weight_norm(m)
            except Exception: pass
            if is_parametrized(m, "weight"):
                try: remove_parametrizations(m, "weight", leave_parametrized=True)
                except Exception: pass
    return pipe, model, items

'''


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    scripts = root / "training" / "scripts"
    if not (scripts / "common.py").exists():
        raise SystemExit(f"not a Paradee checkout (no {scripts/'common.py'}): {root}")

    common = scripts / "common.py"
    text = common.read_text(encoding="utf-8")
    if "ragunath-ravi/Kokoro-82M-Tamil" not in text:
        new, n = re.subn(r"SENTS = \[.*?\n\]", lambda m: TAMIL_SENTS, text, count=1, flags=re.S)
        assert n == 1, "SENTS block not found in common.py"
        new, n = re.subn(
            r"def load_teacher\(.*?\n(?=_mel = )",
            lambda m: LOAD_TEACHER,
            new, count=1, flags=re.S,
        )
        assert n == 1, "load_teacher() not found in common.py"
        common.write_text(new, encoding="utf-8")
        print(f"patched {common}")
    else:
        print(f"already patched: {common}")

    for p in sorted(scripts.glob("*.py")):
        t = p.read_text(encoding="utf-8")
        if "af_heart" in t:
            p.write_text(t.replace("af_heart", "ta_female"), encoding="utf-8")
            print(f"voice af_heart -> ta_female: {p}")
    print(f"paradee patch ok: {root}")


if __name__ == "__main__":
    main()
