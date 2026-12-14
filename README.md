# Paradee-Hokkien — 8 MB Singapore Hokkien TTS (Paradee port)

Code, docs, bench, samples and reusable training recipe for the Singapore Hokkien
port of [Paradee](https://github.com/sahilmahendrakar/paradee), distilled from a
Kokoro-Hokkien teacher trained on
[MERaLiON/MERaLiON-OmniVoice-Hokkien-TTS](https://huggingface.co/MERaLiON/MERaLiON-OmniVoice-Hokkien-TTS)
outputs.

**Model weights, Kokoro teacher, full checkpoints, corpus and audio samples:**
https://huggingface.co/sivasub987/paradee-hokkien-tts

## Result (125-sentence bench, MERaLiON-3-3B-ASR judge, CER ↓)

| System | eval-25 | held-100 | overall |
|---|---:|---:|---:|
| OmniVoice teacher (cloned native ref) | 0.2889 | 0.1995 | 0.2174 |
| **Paradee-Hokkien single (8.49 MB int8 ONNX)** | 0.3727 | 0.1997 | **0.2343** |
| Kokoro-Hokkien teacher (kikiri, 8.3k utts) | 0.5968 | 0.3886 | 0.4303 |

Multi-voice MV3 (3 voices, same 8.49 MB int8 ONNX): `hk_ref` **0.2220**,
`hk_design_m` **0.2402**, `hk_design_f` **0.2828** overall.

![bench](bench/bench_hokkien.png)

## Start here

- **[RECIPE.md](RECIPE.md)** — executable training recipe: exact Modal stages,
  configs, hyperparameters, data layout, artifact map, porting checklist.
- **[HOKKIEN_LEARNINGS.md](HOKKIEN_LEARNINGS.md)** — post-mortems and transferable
  lessons (tone-token placement, zh-init rows, weight-key remap, NaN guards,
  patch-ordering, ASR-judge noise, known G2P limitation).
- **[HOKKIEN_PLAN.md](HOKKIEN_PLAN.md)** — phonology space, route decisions,
  gates, execution log.
- **`teacher/README.md`** — how to load the Kokoro-Hokkien teacher (KModel +
  gap-token rows + parametrized-conv remap).
- **`HF_MODEL_CARD.md`** — full model card (files, bench, samples, licence,
  limitations).
- **`inference.py`**, `hokkien_g2p.py`, `config_hokkien.json`, `configs/`,
  `lexicon` → on HF (size); `scripts/`, `modal_support/`, `modal_app.py` →
  in this repo.
- **`corpus/`** — 8,349 train texts, 125 bench texts, 13,349-row manifest with
  IPA + voice + seconds.
- **`bench/`**, **`samples/`**, **`mv3_samples/`** — chart, per-sentence CER, WAVs.

## Reusable artifacts on Hugging Face

| path on HF | contents |
|---|---|
| `paradee_hk_single_int8.onnx` / `.onnx` | single-voice student (8.49 MB int8 / 34.8 MB fp32) |
| `paradee_hk_mv3_int8.onnx` / `.onnx` | 3-voice student (`voice` = 0/1/2) |
| `pytorch/*.pt` | student halves (deployable, no optimizer state) |
| `teacher/hk_ref/`, `teacher/hk_design_f/`, `teacher/hk_design_m/` | deployable Kokoro-Hokkien teachers (KModel weights + voicepack + config) |
| `teacher_checkpoints/<voice>/` | kikiri Stage-1 (`first_stage.pth`) + Stage-2 (`epoch_2nd_00002.pth`) + config/log |
| `student_checkpoints/single/`, `student_checkpoints/mv3/` | Paradee stage checkpoints with optimizer state |
| `corpus/` | texts + manifests (audio OmniVoice-generated; regenerate via recipe) |
| `RECIPE.md`, `HOKKIEN_LEARNINGS.md`, `HOKKIEN_PLAN.md`, `NOTICE` | recipe, learnings, plan, attribution |

## Pipeline (short)

1. OmniVoice Hokkien (MERaLiON) — native ref clone + 2 design voices → 8,349 sents
   → 7.91 h → MERaLiON-ASR QC → 8,287 clips.
2. G2P: MoE Minnan dictionary + SG exceptions → POJ → IPA + citation-tone tokens
   (tone before nucleus; SG ing→eng shift).
3. Kokoro teacher: `kikiri` StyleTTS2 fine-tune of `hexgrad/Kokoro-82M` (en base,
   gap-token rows from Kokoro-zh, `bert_lr=1e-4`, 3+3 epochs, pre-joint extract).
4. Paradee student: dump → GPU regen → text 8k → decoder 50k → GAN 5k+5k →
   vhead 40k → head-GAN 15k → int8 ONNX.
5. MV3: 2 design teachers (2+3 ep) → 68 shards → style 1→3 → text 8k / vhead 30k /
   vhead-GAN 10k → 3-voice ONNX.
6. Bench 125 sents with MERaLiON-3-3B-ASR; chart; publish.

## Licence

Model weights (student, teacher, checkpoints): **CC BY-NC 4.0** (non-commercial;
inherited from OmniVoice outputs via MERaLiON). Code: Apache-2.0. Lexicon data:
CC BY-SA 4.0 (MoE via g0v/moedict-data-twblg). See `NOTICE` and `HF_MODEL_CARD.md`.
