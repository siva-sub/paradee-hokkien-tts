# Kokoro-Hokkien teacher (Kokoro-82M fine-tune on OmniVoice Hokkien audio)

Three deployable teachers (Singapore Hokkien, 24 kHz, 178 + 13 token vocab,
tone-first IPA). Each folder contains:

- `kokoro_hokkien_kmodel.pth` — pip-`kokoro`-format `KModel` weights (327 MB).
  Keys are prefixed `module.`; convs use `parametrizations.weight.original0/1`
  (new StyleTTS2 convention). Load with `strict=True` after remapping to
  `weight_g/weight_v` if your kokoro build uses legacy weight_norm (see below).
- `voicepack.pt` — `(510, 1, 256)` Kokoro voicepack (first 128 acoustic, last 128 prosodic).
- `config.json` — vocab = Kokoro 178 + tones 1/2/3/4/5/7/8, nasalized `ã ẽ ĩ ũ`,
  apical `ɿ`, `ʑ`.
- `teacher_check.wav` — sanity render.

| folder | voice | F0 (probe) | notes |
|---|---|---:|---|
| `hk_ref/` | native MERaLiON ref speaker | ~256 Hz | 8,287 utts, 3 ep Stage 1 + 3 ep Stage 2 |
| `hk_design_f/` | OmniVoice design "female, young adult" | ~261 Hz | 2,500 utts, 2 ep + 3 ep |
| `hk_design_m/` | OmniVoice design "male, young adult" | ~153 Hz | 2,500 utts, 2 ep + 3 ep |

## Load

```python
import torch, json
from kokoro import KModel

cfg = "teacher/hk_ref/config.json"
wts = "teacher/hk_ref/kokoro_hokkien_kmodel.pth"
model = KModel(repo_id="hexgrad/Kokoro-82M", config=cfg, model=wts).eval()

# Verify: every submodule must load strictly; otherwise convs stay random.
sd = torch.load(wts, map_location="cpu", weights_only=True)
def remap(sub, legacy):
    out = {}
    for k, v in sub.items():
        k = k[7:] if k.startswith("module.") else k
        if legacy:
            k = k.replace(".parametrizations.weight.original0", ".weight_g").replace(
                ".parametrizations.weight.original1", ".weight_v")
        out[k] = v
    return out
for top, sub in sd.items():
    if not hasattr(model, top) or not isinstance(sub, dict):
        continue
    for legacy in (False, True):
        try:
            getattr(model, top).load_state_dict(remap(sub, legacy), strict=True)
            break
        except Exception:
            continue
    else:
        raise RuntimeError(f"{top}: no strict load; do not use this checkpoint")
```

Render with the same tone-first IPA strings the student uses
(`hokkien_g2p.py`, e.g. `我讀詩` → `ɡ2ua tʰ8ak ɕ1i`; keep the spaces or remove
consistently with how you call the model — voicepack indexing is `len(ids) - 3`).
The teacher is also the source of the Paradee training intermediates: see
`teacher_checkpoints/` and `RECIPE.md`.

## Licence

Teacher weights: CC BY-NC 4.0 (trained on OmniVoice-generated audio; Kokoro-82M
base). Attribution: MERaLiON (A*STAR I²R), OmniVoice (k2-fsa/Xiaomi), Kokoro
(hexgrad), kikiri/StyleTTS2 (semidark). See root `NOTICE`.
