#!/usr/bin/env python3
"""Patch a Paradee clone (on the Modal volume) to use the Kokoro-Hokkien teacher.

Idempotent. Usage: python patch_paradee_hk.py <paradee-checkout-root>

Changes in <root>/training/scripts/:
  * common.py SENTS -> MERaLiON demo sentences (held-eval renders)
  * common.py load_teacher() -> KModel(config_hokkien_final.json,
    kokoro_hokkien_final_kmodel.pth) with strict remap reload (same
    loader logic as the Tamil patcher) + Hokkien G2P pipe
    (scripts/hokkien_g2p.py, tone-before-nucleus) + final voicepack loader.
  * every script: "af_heart" -> "hk_ref", "ta_female" -> "hk_ref"
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HK_SENTS = (
    "SENTS = [\n"
    ' "各位来宾大家好，大家今日心情如何？",\n'
    ' "今日个天气好无？",\n'
    ' "我喜欢吃红豆冰。",\n'
    ' "汝食飽未？",\n'
    ' "大家來翕相！",\n'
    "]"
)

LOAD_TEACHER = r'''# patched for Kokoro-Hokkien; marker for patch_paradee.py idempotency: ragunath-ravi/Kokoro-82M-Tamil
def load_teacher(device="cpu", voice="hk_ref", fuse=True):
    import sys as _sys
    import torch as _t, re as _re
    _sys.path.insert(0, "/app/scripts")
    from kokoro import KModel as _KM
    import os as _os2
    _cfg = _os2.environ.get("HK_TEACHER_CFG", "/data/hokkien_corpus/config_hokkien_final.json")
    _wts = _os2.environ.get("HK_TEACHER_MODEL", "/data/hokkien_corpus/kokoro_hokkien_final_kmodel.pth")
    model = _KM(repo_id="hexgrad/Kokoro-82M", config=_cfg, model=_wts).to(device).eval()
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
            print(f"WARNING: {_top} loaded strict=False after g/v remap (see scripts/15_gen_teacher_hokkien.py)")
    from hokkien_g2p import HokkienG2P as _HKG2P
    _hk = _HKG2P()
    class _Pipe:
        pass
    pipe = _Pipe()
    pipe.model = model
    def _g2p(text):
        ipa, _unk = _hk.g2p(text)
        return _re.sub(r"\s+", " ", ipa or "").strip(), None
    pipe.g2p = _g2p
    def _load_voice(v):
        import os as _os
        if isinstance(v, str) and v.endswith(".pt") and _os.path.exists(v):
            return _t.load(v, map_location=device, weights_only=True)
        return _t.load(_os.environ.get("HK_TEACHER_VOICE", "/data/hokkien_corpus/voicepack_final.pt"), map_location=device, weights_only=True)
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
    if "kokoro_hokkien_final_kmodel" not in text:
        new, n = re.subn(r"SENTS = \[.*?\n\]", lambda m: HK_SENTS, text, count=1, flags=re.S)
        assert n == 1, "SENTS block not found in common.py"
        new, n = re.subn(
            r"def load_teacher\(.*?\n(?=_mel = )",
            lambda m: LOAD_TEACHER,
            new, count=1, flags=re.S,
        )
        assert n == 1, "load_teacher() not found in common.py"
        common.write_text(new, encoding="utf-8")
        print(f"patched hk {common}")
    else:
        print(f"already hk-patched: {common}")
    for p in sorted(scripts.glob("*.py")):
        t = p.read_text(encoding="utf-8")
        changed = False
        if "af_heart" in t:
            t = t.replace("af_heart", "hk_ref")
            changed = True
        if "ta_female" in t and p.name != "common.py":
            t = t.replace("ta_female", "hk_ref")
            changed = True
        if changed:
            p.write_text(t, encoding="utf-8")
            print(f"voice -> hk_ref: {p}")
    print(f"paradee hk patch ok: {root}")


if __name__ == "__main__":
    main()
