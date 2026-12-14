---
license: other
license_name: cc-by-nc-4.0
license_link: https://creativecommons.org/licenses/by-nc/4.0/
language:
  - nan
  - zh
pipeline_tag: text-to-speech
library_name: onnx
base_model:
  - hexgrad/Kokoro-82M
  - MERaLiON/MERaLiON-OmniVoice-Hokkien-TTS
tags:
  - text-to-speech
  - tts
  - hokkien
  - southern-min
  - singapore
  - paradee
  - distillation
  - kokoro
  - styletts2
  - onnx
  - on-device
  - low-resource
---

# Paradee-Hokkien (Kokoro-82M → 8 MB student, Singapore Hokkien)

A tiny **Singapore Hokkien** text-to-speech model distilled with the
[Paradee](https://github.com/sahilmahendrakar/paradee) half-wise recipe from a
Kokoro-Hokkien teacher that was itself fine-tuned from
[MERaLiON/MERaLiON-OmniVoice-Hokkien-TTS](https://huggingface.co/MERaLiON/MERaLiON-OmniVoice-Hokkien-TTS)
outputs.

- **Hanzi in → 24 kHz Hokkien speech out**, Singapore colloquial register
  (particles 啦/無/未, 佗/怛/囡仔, loanwords like *suka*)
- **~7.9M parameters**, **8.1 MB int8 ONNX** (fp32 34.8 MB), CPU-only ONNX Runtime
- **citation-tone tokens** (tone digit before the nucleus, Kokoro-zh precedent);
  the contextual predictor learns tone sandhi from data
- G2P shipped: Hanzi → POJ → IPA+tone (`hokkien_g2p.py` + MoE Minnan lexicon),
  **no eSpeak dependency at inference**
- Voices: `hk_ref` (native MERaLiON reference speaker) + two
  OmniVoice **voice-design** speakers (`hk_design_f`, `hk_design_m`) in the
  multi-voice export

## Benchmark (same 125-sentence bench, MERaLiON-3-3B-ASR judge, CER ↓)

![bench](bench/bench_hokkien.png)

| System | eval-25 CER | held-100 CER | overall CER |
|---|---:|---:|---:|
| OmniVoice teacher (MERaLiON, cloned native ref) | 0.2889 | 0.1995 | **0.2174** |
| **Paradee-Hokkien student (ours, 8.1 MB int8)** | 0.3727 | 0.1997 | **0.2343** |
| Kokoro-Hokkien teacher (kikiri StyleTTS2, 8.3k utts) | 0.5968 | 0.3886 | 0.4303 |

- eval-25 = the MERaLiON Hokkien card's evaluation sentences; held-100 = held-out
  conversational corpus sentences never seen in training.
- The 8.1 MB student **matches its OmniVoice teacher on held-out sentences**
  (0.1997 vs 0.1995) and is within 0.017 overall; it beats its own Kokoro
  teacher on the same judge (cleaner duration model).
- Per-sentence outputs and hypotheses: `bench/results_*.json`.

### Multi-voice export (`paradee_hk_mv3_int8.onnx`, 3 voices)

Same 125-sentence bench, same judge, per voice:

| Voice | eval-25 CER | held-100 CER | overall CER | F0 probe |
|---|---:|---:|---:|---:|
| `hk_ref` (native ref speaker) | 0.3630 | 0.1867 | **0.2220** | 253 Hz |
| `hk_design_m` (male, young adult) | 0.3890 | 0.2030 | **0.2402** | 170 Hz |
| `hk_design_f` (female, young adult) | 0.4821 | 0.2330 | **0.2828** | 250 Hz |

Multi-voice training (style tables expanded 1→3, 68 shards = 42 ref + 13 + 13,
text 8k / vhead 30k / vhead-GAN 10k) slightly *improves* the reference voice over the
single-voice model (0.2220 vs 0.2343 overall). The two OmniVoice design voices are
intelligible Hokkien speakers; the male voice is clearly distinct (F0 170 Hz), the
design female differs from `hk_ref` in timbre/reading rather than pitch.

### Samples (synthetic)

`hk_ref` (single-voice export):
- 你阿母煮的菜真好食 — `samples/eval000_student.wav`
- 週末去超市買點物件，順便去公園 — `samples/eval011_student.wav`
- 汝食飽未？ — `samples/eval024_student.wav`
- 今仔日办公室真多人，大家日日去办公室。 — `samples/held021_student.wav`

`hk_ref` / `hk_design_f` / `hk_design_m` (MV3 export, same sentence 你阿母煮的菜真好食):
`samples/eval000_student.wav`, `mv3_samples/held_1_hk_design_f_paradee_int8.wav`,
`mv3_samples/held_1_hk_design_m_paradee_int8.wav`;
same OmniVoice teacher text in `samples/eval000_clone.wav`; Kokoro teacher in
`samples/eval000_teacher.wav`.

## Quick start (ONNX Runtime only)

```bash
pip install onnxruntime numpy soundfile opencc-python-reimplemented
python inference.py "你阿母煮的菜真好食" --out out.wav
python inference.py "汝食飽未？" --voice 1 --model paradee_hk_mv3_int8.onnx
```

```python
from inference import synth
wav = synth("今仔日办公室真多人，大家日日去办公室。", "paradee_hk_single_int8.onnx")
```

Input vocabulary: 178 Kokoro tokens + 13 added gap-id tokens
(tones 1/2/3/4/5/7/8, nasalized `ã ẽ ĩ ũ`, apical `ɿ`, `ʑ`) — see
`config_hokkien.json` and `hokkien_vocab_additions.json`.


## 🔊 Listen (synthetic samples)

**Same text, our 8.1 MB student vs the OmniVoice teacher** — 你阿母煮的菜真好食:

| Student (ours, int8) | OmniVoice teacher (cloned ref) | Kokoro-Hokkien teacher |
|---|---|---|
| <audio controls src="https://huggingface.co/sivasub987/paradee-hokkien-tts/resolve/main/samples/eval000_student.wav"></audio> | <audio controls src="https://huggingface.co/sivasub987/paradee-hokkien-tts/resolve/main/samples/eval000_clone.wav"></audio> | <audio controls src="https://huggingface.co/sivasub987/paradee-hokkien-tts/resolve/main/samples/eval000_teacher.wav"></audio> |

**More student samples** (single-voice export):

| 週末去超市買點物件，順便去公園 | 汝食飽未？ | 今仔日办公室真多人，大家日日去办公室。 |
|---|---|---|
| <audio controls src="https://huggingface.co/sivasub987/paradee-hokkien-tts/resolve/main/samples/eval011_student.wav"></audio> | <audio controls src="https://huggingface.co/sivasub987/paradee-hokkien-tts/resolve/main/samples/eval024_student.wav"></audio> | <audio controls src="https://huggingface.co/sivasub987/paradee-hokkien-tts/resolve/main/samples/held021_student.wav"></audio> |

**MV3 voices** — 你阿母煮的菜真好食 (`hk_ref` / `hk_design_m` / `hk_design_f`):

| hk_ref | hk_design_m | hk_design_f |
|---|---|---|
| <audio controls src="https://huggingface.co/sivasub987/paradee-hokkien-tts/resolve/main/samples/eval000_student.wav"></audio> | <audio controls src="https://huggingface.co/sivasub987/paradee-hokkien-tts/resolve/main/mv3_samples/held_1_hk_design_m_paradee_int8.wav"></audio> | <audio controls src="https://huggingface.co/sivasub987/paradee-hokkien-tts/resolve/main/mv3_samples/held_1_hk_design_f_paradee_int8.wav"></audio> |

**Second MV3 sentence** — 今仔日办公室真多人，大家日日去办公室。 (`hk_ref` / `hk_design_m` / `hk_design_f`):

| hk_ref | hk_design_m | hk_design_f |
|---|---|---|
| <audio controls src="https://huggingface.co/sivasub987/paradee-hokkien-tts/resolve/main/mv3_samples/held_2_hk_ref_paradee_int8.wav"></audio> | <audio controls src="https://huggingface.co/sivasub987/paradee-hokkien-tts/resolve/main/mv3_samples/held_2_hk_design_m_paradee_int8.wav"></audio> | <audio controls src="https://huggingface.co/sivasub987/paradee-hokkien-tts/resolve/main/mv3_samples/held_2_hk_design_f_paradee_int8.wav"></audio> |

## Model files

| File | Size | Contents |
|---|---:|---|
| `paradee_hk_single_int8.onnx` | 8.1 MB | single voice (`hk_ref`), int8 |
| `paradee_hk_single.onnx` | 34.8 MB | single voice, fp32 |
| `paradee_hk_mv3_int8.onnx` | ~8.1 MB | 3 voices (`input_ids`, `speed`, `voice`) |
| `paradee_hk_mv3.onnx` | 34.8 MB | 3 voices, fp32 |
| `pytorch/text_side_hk.pt`, `vhead_hk.pt` | 17 MB + 15 MB | single-voice student halves |
| `pytorch/text_side_hkmv3.pt`, `vhead_hkmv3.pt` | | multi-voice student halves |
| `config_hokkien.json` | | 178 + 13 vocab |
| `hokkien_g2p.py` + `lexicon/` | 17 KB + 10 MB | Hanzi→POJ→IPA+tone G2P + MoE Minnan dictionary |
| `teacher/hk_ref/` | 328 MB | **Kokoro-Hokkien teacher** (KModel weights + voicepack + config) |
| `teacher/hk_design_f/`, `teacher/hk_design_m/` | 328 MB each | design-voice teachers |
| `teacher_checkpoints/` | 2.8–4.5 GB per voice | kikiri Stage-1 + Stage-2 checkpoints (resume / re-extract) |
| `student_checkpoints/single/`, `student_checkpoints/mv3/` | ~575 MB | Paradee full stage checkpoints (optimizer state included) |
| `corpus/` | 3 MB | training texts + manifests (id, text, IPA, voice, seconds) |
| `RECIPE.md`, `HOKKIEN_LEARNINGS.md`, `HOKKIEN_PLAN.md` | | reusable training recipe + post-mortems + plan |

Voices in the multi-voice export: `0 = hk_ref` (native Singapore Hokkien
reference speaker from the MERaLiON repo), `1 = hk_design_f` (female, young
adult), `2 = hk_design_m` (male, young adult).

## Kokoro-Hokkien teacher + checkpoints (for reuse)

Everything needed to resume, re-extract, re-render or re-distill — not just the final ONNX:

- **Teacher models** (deployable `KModel` weights + `(510,1,256)` voicepack + config):
  [`teacher/hk_ref/`](https://huggingface.co/sivasub987/paradee-hokkien-tts/blob/main/teacher/hk_ref/), [`teacher/hk_design_f/`](https://huggingface.co/sivasub987/paradee-hokkien-tts/blob/main/teacher/hk_design_f/),
  [`teacher/hk_design_m/`](https://huggingface.co/sivasub987/paradee-hokkien-tts/blob/main/teacher/hk_design_m/). See [`teacher/README.md`](https://huggingface.co/sivasub987/paradee-hokkien-tts/blob/main/teacher/README.md)
  for the loading snippet (gap-token rows, parametrized-conv remap, tone-first IPA).
- **Teacher checkpoints** (kikiri StyleTTS2, resume or re-extract voicepacks):
  `teacher_checkpoints/hk_ref/{first_stage.pth, epoch_2nd_00002.pth, config_tamil_hokkien.yml, train.log, tensorboard/}`
  and `teacher_checkpoints/hk_design_{f,m}/{first_stage.pth, epoch_2nd_00002.pth, config_hk_design.yml, train.log, tensorboard/}`.
  `first_stage.pth` = last Stage-1 (style encoder source); `epoch_2nd_00002.pth` = final
  pre-joint Stage-2 (chosen because the joint epoch-4 OOMs on 22 GB).
- **Student full checkpoints** (Paradee stages with optimizer state):
  `student_checkpoints/single/{text_s+mlp_hk, dec_A_hk, dec_A_hk_gan10, dec_A_hk_gan3, vh2_hk_full, vh2_hk_fullgan}/last.pt`
  and `student_checkpoints/mv3/{text_s+mlp_hkmv3, vh2_hkmv3_full, vh2_hkmv3_fullgan}/last.pt`.
- **Training recipe:** [`RECIPE.md`](https://huggingface.co/sivasub987/paradee-hokkien-tts/blob/main/RECIPE.md) — exact Modal stages, data layout,
  configs, hyperparameters, gates, and a porting checklist. It links
  [`HOKKIEN_LEARNINGS.md`](https://huggingface.co/sivasub987/paradee-hokkien-tts/blob/main/HOKKIEN_LEARNINGS.md) (post-mortems: tone-token placement,
  zh-init rows, weight-key remap, NaN guards, patch-ordering, ASR-judge noise, G2P limits)
  and [`HOKKIEN_PLAN.md`](https://huggingface.co/sivasub987/paradee-hokkien-tts/blob/main/HOKKIEN_PLAN.md) (phonology space + execution log).
- **Corpus prompts:** [`corpus/corpus_texts.jsonl`](https://huggingface.co/sivasub987/paradee-hokkien-tts/blob/main/corpus/corpus_texts.jsonl) (8,349 train
  texts), [`corpus/bench_texts.jsonl`](https://huggingface.co/sivasub987/paradee-hokkien-tts/blob/main/corpus/bench_texts.jsonl) (eval-25 + held-100),
  [`corpus/corpus_manifest.jsonl`](https://huggingface.co/sivasub987/paradee-hokkien-tts/blob/main/corpus/corpus_manifest.jsonl) (id, text, IPA, voice,
  seconds, split). Audio is OmniVoice-generated; regenerate with the recipe or request it.

### Known limitations

- **G2P notation** (published weights are training-consistent; do not change the
  tokenizer without retraining): `C+ng` syllabic rhymes (`sng`, `thng`, `pn̄g`, `mn̂g`, …)
  are tokenized as `n g` instead of `ŋ` (2.9% of syllables, 41/125 bench sentences) and
  palatal `-ing` syllables (`tsîng`, `tshing`) skip the SG `ing→eng` shift (0.35%).
  The model still reaches 0.20 held-100 CER on sentences containing them (e.g. 飯
  `pn̄g` decodes correctly), so this is a notation defect the model absorbs, not a
  pronunciation collapse. Fix the parser as described in
  [`HOKKIEN_LEARNINGS.md`](https://huggingface.co/sivasub987/paradee-hokkien-tts/blob/main/HOKKIEN_LEARNINGS.md) §1.4 before any retrain.
- Tone contours are learned but smoother than idealized citation tones; tone
  minimal-pair ASR on 1–2-syllable clips is too noisy to be a gate (use F0
  dispersion, see learnings).
- `hk_design_f` has F0 close to `hk_ref` (250 vs 253 Hz) — different timbre/reading,
  not pitch; `hk_design_m` is clearly distinct (170 Hz).
- eval-25 is harder for our student than held-100 (0.3727 vs 0.1997); do not
  compare eval-25 to the OmniVoice card's 0.31 without the same subset/judge.

## How it was built

Full executable recipe: [`RECIPE.md`](https://huggingface.co/sivasub987/paradee-hokkien-tts/blob/main/RECIPE.md); post-mortems: [`HOKKIEN_LEARNINGS.md`](https://huggingface.co/sivasub987/paradee-hokkien-tts/blob/main/HOKKIEN_LEARNINGS.md).

1. **Teacher (OmniVoice):** MERaLiON-OmniVoice-Hokkien-TTS, cloned native
   reference voice (7.6 s) and voice-design speakers; 8,349 Hanzi sentences
   generated, ASR-QC'd (sample-1200 mean CER 0.201 → 8,287 kept).
2. **G2P:** MoE *Dictionary of Frequently-Used Taiwan Minnan* (via
   `g0v/moedict-data-twblg`) + Singapore colloquial exception layer; POJ→IPA
   with the SG `ing→eng` shift; tone emitted before the nucleus.
3. **Kokoro-Hokkien teacher:** `kikiri` StyleTTS2 fine-tune of `hexgrad/Kokoro-82M`
   (Stage 1 + Stage 2, en base, gap-token embeddings initialised from
   Kokoro-82M-v1.1-zh, bert LR raised); voicepack extracted from
   Stage-1 style encoder + Stage-2 predictor encoder.
4. **Paradee distillation:** teacher intermediates (`ids/dur/pred_dur/d/t_en/F0/N/audio`)
   → GPU re-render → text student → decoder A → GAN mel×10 → GAN mel×3 →
   v2 harmonic head → head GAN → int8 ONNX export.

## Licence and attribution

**Model weights (student, teacher, checkpoints): CC BY-NC 4.0 (non-commercial).**
They are a derivative of outputs of *MERaLiON-OmniVoice-Hokkien-TTS*, which is built
on OmniVoice (CC-BY-NC base weights). Research / non-commercial use only. Code
(`inference.py`, `hokkien_g2p.py`, `modal_app.py`, scripts) Apache-2.0; lexicon data
CC BY-SA 4.0. For commercial
use, contact the upstream rights holders or rebuild the teacher from
appropriately licensed Hokkien speech.

- MERaLiON-OmniVoice-Hokkien-TTS — © A*STAR I²R, MERaLiON-3 Public Licence
  (MIT terms, acknowledgment required). We acknowledge MERaLiON's role.
- OmniVoice — k2-fsa / Xiaomi (CC-BY-NC model, Apache-2.0 code).
- Kokoro-82M — hexgrad (Apache-2.0); Kokoro-82M-v1.1-zh for gap-row init.
- kikiri-tts / StyleTTS2 fork — semidark (Apache-2.0 / MIT); StyleTTS2 — Li et al.
- Paradee — Sahil Mahendrakar (Apache-2.0).
- MoE Minnan dictionary data — 教育部臺灣閩南語常用詞辭典, via g0v/moedict-data-twblg
  (CC BY-SA 4.0); the lexicon files are derivatives under CC BY-SA 4.0.
- The Singapore colloquial G2P exceptions and all generated training data are
  this project's own work.

## Citation

```bibtex
@misc{paradee-hokkien-2026,
  title={Paradee-Hokkien: an 8 MB Singapore Hokkien TTS student distilled from OmniVoice via Kokoro},
  author={Sivasubramanian Ramanathan},
  year={2026},
  url={https://huggingface.co/sivasub987/paradee-hokkien-tts}
}
```
