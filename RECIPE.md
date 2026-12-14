# Singapore Hokkien Paradee — reusable training recipe

Everything you need to reproduce (or port to another low-resource language)
the **Kokoro-Hokkien teacher** and the **8 MB Paradee-Hokkien student** published at
[sivasub987/paradee-hokkien-tts](https://huggingface.co/sivasub987/paradee-hokkien-tts).
The plan and measured post-mortems are in [HOKKIEN_PLAN.md](HOKKIEN_PLAN.md) and
[HOKKIEN_LEARNINGS.md](HOKKIEN_LEARNINGS.md); this file is the executable recipe.

## 0. What gets built

```
MERaLiON-OmniVoice-Hokkien-TTS (teacher 0; MERaLiON-3 Public Licence)
   │  clone native ref (7.6 s) + 2 design voices ("female/male, young adult")
   ▼
8,349 Hanzi sentences → OmniVoice audio (7.91 h) → MERaLiON-ASR QC → 8,287 clips
   │  Hanzi → POJ → IPA + citation-tone tokens   (scripts/hokkien_g2p.py)
   ▼
Kokoro-Hokkien teacher ("kikiri" StyleTTS2 fine-tune of hexgrad/Kokoro-82M)
   │  Stage 1 (3 epochs; 8,287 utts → 7,873 train / 414 val)
   │  Stage 2 (3 ep; OOM at joint epoch 4 → extract from epoch_2nd_00002)
   │  voicepack = style_encoder (Stage 1) ⊕ predictor_encoder (Stage 2) → (510,1,256)
   ▼
Paradee teacher intermediates (ids/dur/pred_dur/d/t_en/F0/N/audio)
   │  GPU re-render (4×L4, CPU-canonical STFT, fixed seed)
   ▼
Paradee student: text student → decoder A → GAN mel×10 → GAN mel×3
   │  → v2 harmonic head → head GAN → int8 ONNX (8.49 MB)
   ▼
MV3: 2 design-voice teachers (2+3 ep, 2,500 utts each) → 68-shard 3-voice set
   │  style tables 1→3 → text 8k / vhead 30k / vhead-gAN 10k → 3-voice ONNX
   ▼
Bench (125 sentences, MERaLiON-3-3B-ASR judge) → publish
```

Published results: single voice overall CER **0.2343** (OmniVoice teacher 0.2174,
Kokoro teacher 0.4303); MV3 `hk_ref` 0.2220, `hk_design_m` 0.2402, `hk_design_f` 0.2828.

## 1. Environment

All stages are Modal functions in [`modal_app.py`](modal_app.py) using a volume
mounted at `/data` (`paradee-tamil-data`) and named images:

| image | purpose | key deps |
|---|---|---|
| `image` | main: Paradee training, G2P, export, benches | torch≥2.4, kokoro≥0.9.2, phonemizer-fork, onnxruntime, opencc-python-reimplemented |
| `kikiri_image` | Kokoro fine-tune + precompute | torch 2.8.0+cu128, accelerate, kokoro≥0.9.2, librosa, munch, monotonic_align, opencc-python-reimplemented |
| `omni_image` | OmniVoice teacher generation | torch 2.8.0+cu128, omnivoice, soundfile, transformers (needs ≥5) |
| `asr_image` | MERaLiON-3-3B-ASR judge | transformers ≥4.48,<5, meralion-3-asr, librosa, opencc |

Note: `omni_image` and `asr_image` need **incompatible transformers majors**
(OmniVoice needs ≥5, MERaLiON-ASR needs <5) — they are deliberately separate images.
All functions return JSON strings (`J(obj)`) so local runs don't need torch.

## 2. Step-by-step (reference voice `hk_ref`)

### 2.1 Text corpus + G2P

```bash
# workspace
python scripts/hokkien_g2p.py --audit                  # 25/25 eval coverage, minimal pairs distinct
python scripts/hokkien_corpus_texts.py                 # 8,349 train texts + bench (eval25 + held100)
modal volume put paradee-tamil-data data/hokkien/corpus_texts.jsonl hokkien/corpus_texts.jsonl
modal volume put paradee-tamil-data data/hokkien/bench_texts.jsonl hokkien/bench_texts.jsonl
```

- G2P: MoE Minnan dictionary (`g0v/moedict-data-twblg` → `data/hokkien/dict-twblg*.json`)
  + SG exception layer (`SG_EXCEPTIONS` in `scripts/hokkien_g2p.py`), OpenCC s2t,
  heteronym preference `白 > unmarked > 俗 > 替 > 文`, longest-word matching.
- Tone emitted **before** the nucleus (e.g. `詩死四時是` → `ɕ1i ɕ2i ɕ3i ɕ5i ɕ7i`,
  `薛蝕` → `ɕ4ih ɕ8ih`); SG `ing→eng` shift applied in the parser
  (e.g. `頂 tíng → t2eŋ`, `冰 ping → p1eŋ`; `明 bîn` keeps `i` because its coda is *n*).
  **Known limitation** (see HOKKIEN_LEARNINGS.md §G2P): `C+ng` rhymes (`sng`, `thng`,
  `mn̂g`, …) were emitted as literal `n g` tokens instead of `ŋ`, and palatal `-ing`
  (`tsîng`, `tshing`) skipped the SG shift — 2.9% / 0.35% of syllables in the corpus.
  The published weights were trained with that tokenization, so the shipped G2P matches
  them; fix the parser before any retrain (patch described in learnings).
- Vocab: Kokoro 178 tokens + 13 gap-id tokens (tones 1/2/3/4/5/7/8, `ã ẽ ĩ ũ ɿ ʑ`)
  → `configs/hokkien_vocab_additions.json`.

### 2.2 Teacher POC + sandhi clips (optional but recommended)

```bash
modal run modal_app.py --stage hokkien_poc      # clone ref + 25 eval sents + design probe
modal run modal_app.py --stage hokkien_judge    # MERaLiON-ASR CER (was 0.37 raw / 0.30 excl. one outlier)
modal run modal_app.py --stage hokkien_sandhi   # tone-set clips alone vs before 好
```

Measured: cloned ref CER 0.37 (card 0.31), design voices 0.11–0.22 → design voices are
viable for multi-voice. Tone-set F0 contours are too noisy for hand sandhi rules →
**citation-tone tokens, predictor learns sandhi from context** (see learnings).

### 2.3 Corpus generation + QC

```bash
modal run modal_app.py --stage hokkien_gen      # OmniVoice clone, batch=8, language="nan"
modal run modal_app.py --stage hokkien_qc       # sample-1200 ASR CER≤0.45 + duration heuristics
modal run modal_app.py --stage hk_outlier_scan  # optional: DC/crest/HF outlier check
```

- 8,349 prompts → 7.91 h audio, 42 shards of 200 rows (`/data/hokkien_corpus/wav`, `manifest.jsonl`).
- QC: sample 1,200 → mean CER 0.2012, 62 dropped → `kept.jsonl` **8,287** rows.
- Design voices: `--stage hk_design_gen --voice hk_design_f --instruct "female, young adult" --limit 2500`
  (same for `hk_design_m`, "male, young adult").

### 2.4 Kokoro-Hokkien teacher (kikiri)

```bash
modal run modal_app.py --stage hokkien_precompute                 # synth data + mel cache + kikiri prep
modal run modal_app.py --stage kikiri_hokkien --epochs1 3 --epochs2 5 --bs 4 --bert-lr 0.0001
# if OOM at joint epoch 4 (expected on 22 GB):
modal run modal_app.py --stage hokkien_extract --voice epoch_2nd_00002.pth
```

Under the hood (`kikiri_hokkien`):
1. Clone `semidark/kikiri-tts` + build `monotonic_align`.
2. Dataset: `dataset/audio/hokkien_ref/<id>.wav` symlinks + `metadata.csv` + `phonemes.csv`
   (IPA from G2P) → `prepare_training.py prepare` (7,873 train / 414 val) → OOD texts.
3. Base: `hexgrad/Kokoro-82M` `kokoro-v1_0.pth`, legacy `weight_g/weight_v` **renamed to
   `parametrizations.weight.original0/1`** (89 convs; without this, silent random init).
4. Gap-id rows (tones/nasalized/apical) **initialised from `Kokoro-82M-v1.1-zh`**
   (tone7←zh tone2? code donors: {"7":"2","8":"3","ã":"a","ẽ":"e","ĩ":"i","ũ":"u","ɔ̃":"ɔ"})
   with ±0.01 noise — see learnings: otherwise tone tokens are ignored.
5. Config: `kikiri-tts/configs/config_german_ft.yml` + `batch_size 4`, `epochs_1st 3`,
   `epochs_2nd 5`, `bert_lr 1e-4`, `lr 1e-4`, `ft_lr 1e-4`, `joint_epoch 3`, `TMA_epoch 0`,
   `diff_epoch 999`, `save_freq 1`.
6. Guard patch in `train_first.py` (idempotent, `hk_patch_guard`): `torch.manual_seed(1234)`,
   skip non-finite loss / y_rec > 10 batches, grad clip 5.0 — fixes NaN from early
   decoder explosions (details in learnings).
7. Stage 2 runs from `first_stage.pth`; on 22 GB the joint (SLM) epoch OOMs → extract
   from the last pre-joint `epoch_2nd_*.pth`.
8. `extract_voicepack.py --model <stage2> --style-encoder-model <first_stage>` →
   `(510,1,256)` voicepack; reverse-convert to pip-Kokoro naming
   (`module.` strip-then-add, no double prefix); `teacher_check.wav` sanity render.

Teacher gates: benchmark `hokkien_bench` + `hokkien_bench_judge` → `teacher_results.json`
(eval25 0.5968 / held100 0.3886 / overall 0.4303). Min-pair F0 dispersion and CER are in
the plan. Design teachers: `hk_design_finetune --voice hk_design_f --epochs1 2 --epochs2 3 --bs 4`.

### 2.5 Paradee student (single voice)

```bash
modal run modal_app.py --stage hk_gen_dump                       # teacher intermediates → /data/teacher_hk
modal run modal_app.py --stage hk_warm                           # paradee clone + patches + link shards
modal run modal_app.py --stage regen_gpu --teacher-dir /data/teacher_hk
modal run modal_app.py --stage normalize_shards --teacher-dir /data/teacher_hk
modal run modal_app.py --stage hk_train_text --steps 8000
modal run modal_app.py --stage hk_train_decoder1 --steps 50000
modal run modal_app.py --stage hk_train_decoder_gan10 --steps 5000
modal run modal_app.py --stage hk_train_decoder_gan3 --steps 5000
modal run modal_app.py --stage hk_train_vhead --steps 40000
modal run modal_app.py --stage hk_train_vhead_gan --steps 15000
modal run modal_app.py --stage hk_export
modal run modal_app.py --stage hk_student_bench && modal run modal_app.py --stage hk_student_judge
```

Hyperparameters (from `hk_train_*`):
- text: 8,000 steps, bs 32, lr 5e-4, 42 shards; eval dur_mae 0.017 fr / F0 RMSE 11.5 Hz.
- decoder A: 50,000 steps, bs 16 → DTW 0.387.
- GAN: mel-weight 10, 5k steps, bs 8 (DTW 0.419) → mel-weight 3, 5k, bs 8, `--shards 8` (DTW 0.449).
- vhead v2: `--fine-stft --harm-weight 2 --mod-weight 5 --trunk checkpoints/dec_A_hk_gan3/last.pt`,
  40k steps, bs 16 → DTW 0.466; head GAN: 15k, bs 8 from `vh2_hk_full` → DTW 0.4625.
- export: `export_paradee_v1_1.py` → fp32 34.8 MB + int8 8.49 MB.
- student bench: eval25 0.3727 / held100 0.1997 / overall 0.2343.

**Critical**: `regen_gpu` re-renders with the *patched* `common.load_teacher`. When
patching the Paradee clone, the HK patcher must run *after* the standard patcher and
the standard patcher's idempotency marker must be kept (the HK `load_teacher` carries
a marker comment) — otherwise the Tamil patcher silently restores the Tamil teacher and
the whole corpus is rendered with the wrong voice (we hit this; student CER 0.93).

### 2.6 Multi-voice (MV3: ref + design_f + design_m)

```bash
# after design corpora exist (2,500 sents each):
modal run modal_app.py --stage hk_design_finetune --voice hk_design_f --epochs1 2 --epochs2 3 --bs 4
modal run modal_app.py --stage hk_design_finetune --voice hk_design_m --epochs1 2 --epochs2 3 --bs 4
modal run modal_app.py --stage hk_design_dump --voice hk_design_f     # → /data/teacher_hk_hk_design_f
modal run modal_app.py --stage hk_design_dump --voice hk_design_m
modal run modal_app.py --stage hk_design_regen --voice hk_design_f    # own teacher via HK_TEACHER_* env
modal run modal_app.py --stage hk_design_regen --voice hk_design_m
modal run modal_app.py --stage normalize_shards --teacher-dir /data/teacher_hk_hk_design_f
modal run modal_app.py --stage normalize_shards --teacher-dir /data/teacher_hk_hk_design_m
modal run modal_app.py --stage hk_mv3_prepare     # tag voice 0/1/2, link 68 shards
modal run modal_app.py --stage hk_expand_mv3      # style 1→3: (1,32)→(3,32), (1,16)→(3,16)
modal run modal_app.py --stage hk_train_text_mv3 --steps 8000
modal run modal_app.py --stage hk_train_vhead_mv3 --steps 30000
modal run modal_app.py --stage hk_train_vhead_gan_mv3 --steps 10000
modal run modal_app.py --stage hk_export_mv3
modal run modal_app.py --stage hk_mv3_bench && modal run modal_app.py --stage hk_mv3_judge
```

MV3: text DTW 0.407, vhead 0.4515, vhead-GAN 0.4466; bench `hk_ref` 0.2220,
`hk_design_m` 0.2402, `hk_design_f` 0.2828; voices distinct (F0 253 / 170 / 250 Hz).

### 2.7 Bench, chart, release

```bash
modal run modal_app.py --stage hk_clone_bench && modal run modal_app.py --stage hk_clone_judge
python scripts/16_hk_chart.py
modal run modal_app.py --stage hk_release_pts --voice all
```

Bench = MERaLiON card eval-25 + 100 held-out corpus sentences, judge
MERaLiON-3-3B-ASR (CER). Reference numbers: OmniVoice clone 0.2174 overall;
student 0.2343; Kokoro teacher 0.4303.

## 3. Published artifacts (HF repo layout)

| path | contents | reuse |
|---|---|---|
| `paradee_hk_single_int8.onnx` / `paradee_hk_single.onnx` | single-voice student | `inference.py` |
| `paradee_hk_mv3_int8.onnx` / `paradee_hk_mv3.onnx` | 3-voice student (`voice` 0/1/2) | `inference.py --voice N` |
| `pytorch/text_side_hk.pt`, `vhead_hk.pt` | student halves (single) | initialise/continue distillation |
| `pytorch/text_side_hkmv3.pt`, `vhead_hkmv3.pt` | student halves (MV3) | initialise MV |
| `teacher/hk_ref/{kokoro_hokkien_kmodel.pth, voicepack.pt, config.json, teacher_check.wav}` | deployable Kokoro-Hokkien teacher | Kokoro `KModel` + remap loader |
| `teacher/hk_design_f/…`, `teacher/hk_design_m/…` | design-voice teachers | same |
| `teacher_checkpoints/hk_ref/{first_stage.pth, epoch_2nd_00002.pth, config_tamil_hokkien.yml, train.log}` | kikiri Stage-1 + Stage-2 checkpoints | resume / re-extract voicepacks |
| `teacher_checkpoints/hk_design_{f,m}/…` | design teacher checkpoints (2 ep + 3 ep) | same |
| `student_checkpoints/single/<stage>/last.pt` | text, dec_A, gan10, gan3, vhead, vhead_gan (optimizer state included) | resume any student stage |
| `student_checkpoints/mv3/<stage>/last.pt` | text_mv3, vhead_mv3, vhead_gan_mv3 | resume MV3 |
| `config_hokkien.json`, `hokkien_vocab_additions.json` | 178+13 vocab | G2P + ONNX ids |
| `hokkien_g2p.py`, `lexicon/` | Hanzi→POJ→IPA+tone + MoE dicts | `inference.py` |
| `corpus/corpus_texts.jsonl`, `bench_texts.jsonl`, `corpus_manifest.jsonl` | texts + ids/IPA | re-generate audio or reuse prompts |
| `RECIPE.md`, `HOKKIEN_PLAN.md`, `HOKKIEN_LEARNINGS.md` | recipe, plan, post-mortems | read before porting |
| `bench/`, `samples/`, `mv3_samples/` | chart, per-sentence CER, WAVs | comparison |

### Using the teacher

```python
import torch
from kokoro import KModel
# config.json = 178-token vocab + 13 additions; kmodel.pth = converted pip-Kokoro
# weights with `module.` prefix, parametrized convs in original0/1 form.
model = KModel(repo_id="hexgrad/Kokoro-82M", config="teacher/hk_ref/config.json",
               model="teacher/hk_ref/kokoro_hokkien_kmodel.pth").eval()
# If any convs load randomly, remap parametrizations.weight.original0→weight_g,
# original1→weight_v and reload (see scripts/15_gen_teacher_hokkien.py::load_model).
```
Voicepacks are `(510,1,256)` Kokoro format; first 128 acoustic, last 128 prosodic.
The teacher uses the same tone-first IPA ids as `config_hokkien.json`.

## 4. Porting to another language (short checklist)

1. **Teacher choice**: need a model that can generate target-language audio from text
   and exposes voice cloning/design (here OmniVoice via MERaLiON). Check its licence first.
2. **Phonology space first** (inventory, tones/sandhi, orthography → IPA, tone-token
   placement, common segments) — the plan's §2A is a template.
3. **G2P**: dictionary + exception layer + coverage audit ≥98%; never silently alias
   distinct phonemes; keep a tone-first (or otherwise causal-friendly) token order.
4. **Corpus**: generate ~8k sentences (~8 h); ASR-QC with a language-capable ASR;
   hold out 100+ in-distribution and a small standard eval set.
5. **Teacher**: Kokoro fine-tune (kikiri) if the target audio can be labelled in Kokoro's
   IPA space; otherwise choose a teacher compatible with Paradee's intermediate dump.
6. **Student**: Paradee `gen_teacher` → GPU regen → text → decoder A → GANs → vhead →
   vhead-GAN → int8; gates: DTW, duration/F0 eval, ASR CER vs teacher, probes, listening.
7. **Multi-voice**: design/cloned extra voices, per-voice teacher, style-table expansion,
   mixed shards with voice tags.
8. **Publish** with teacher, checkpoints, recipe, learnings, and honest licence notes.

## 5. Known traps (checklist — full stories in HOKKIEN_LEARNINGS.md)

- Kokoro checkpoints: `parametrizations.weight.original0/1` vs legacy `weight_g/v` →
  silent random init. Always assert after loading.
- kikiri `prepare_training` needs numeric speaker ids (0), and `monotonic_align` must be
  pip-installed from the cloned repo.
- English Kokoro base + new gap tokens: initialise gap rows from Kokoro-zh; raise `bert_lr`
  to 1e-4; emit tone tokens before the nucleus.
- Early decoder explosions → NaN: skip non-finite / y_rec > 10 batches + grad clip + seed.
- 22 GB GPU: kikiri joint epoch OOMs → extract pre-joint checkpoint.
- Patch ordering: standard Paradee patcher after HK patcher can clobber teacher loading;
  keep the `${TAMIL_REPO}` marker in the HK loader or run HK patch last (and verify
  `regen` uses the right teacher — check the render text match).
- `--trunk` (decoder) vs `--init-from` (vhead checkpoint) in `train_vhead.py`.
- `normalize_shards` after GPU regen (CUDA tensors crash CPU collate/export).
- Bench: spaces are tokens (id 16); keep them when building ids.
- ASR judges are noisy on 1–2-syllable clips — use F0/acoustic checks for tone gates.

## 6. Citation

```bibtex
@misc{paradee-hokkien-2026,
  title={Paradee-Hokkien: an 8 MB Singapore Hokkien TTS student distilled from OmniVoice via Kokoro},
  author={Sivasubramanian Ramanathan},
  year={2026},
  url={https://huggingface.co/sivasub987/paradee-hokkien-tts}
}
```
